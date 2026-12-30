import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch

from engine.config import EngineConfig
from engine.events import EventLog
from engine.kv import mib
from engine.metrics import MetricsCollector
from engine.naive_server import NaiveAcceptAllServer
from engine.request import RequestResult
from sim.workload import ACT1_HOG_COUNT, build_act1_workload

DEFAULT_VRAM_FRACTION = 0.6


def _fmt(value: float | None, digits: int = 2) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Act 1 - the OOM crash")
    parser.add_argument("--model-id", default=EngineConfig.model_id)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "act1")
    parser.add_argument("--hogs", type=int, default=ACT1_HOG_COUNT)
    parser.add_argument(
        "--vram-fraction",
        type=float,
        default=DEFAULT_VRAM_FRACTION,
        help=(
            "PyTorch per-process CUDA allocator cap as a fraction of total VRAM. "
            "Use 1.0 to run uncapped (on Windows WDDM this pages to host RAM instead of OOM)."
        ),
    )
    parser.add_argument(
        "--dashboard",
        action="store_true",
        help="Serve the live dashboard during the run and stay open until Ctrl+C.",
    )
    parser.add_argument("--dashboard-port", type=int, default=8765)
    parser.add_argument(
        "--no-open", action="store_true", help="Do not open the browser automatically."
    )
    args = parser.parse_args()

    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    log_lines: list[str] = []

    def log(message: str = "") -> None:
        print(message, flush=True)
        log_lines.append(message)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    config = EngineConfig(model_id=args.model_id, seed=args.seed)
    fraction = args.vram_fraction
    if fraction is not None and fraction >= 1.0:
        fraction = None
    log(
        f"Act 1 - The OOM crash | model={config.model_id} | "
        f"dtype={config.dtype} | device={config.device}"
    )
    log(
        "Naive accept-all server: every arrival is admitted immediately, KV is held for "
        "all in-flight requests, decode is FIFO. No KV accounting, no admission control, "
        "no eviction."
    )
    log()
    if fraction:
        log(f"Loading model with allocator cap {fraction:.2f} x total VRAM ...")
    else:
        log("Loading model (no allocator cap) ...")
    load_start = time.perf_counter()
    server = NaiveAcceptAllServer(config, vram_fraction=fraction)
    log(f"Model loaded in {time.perf_counter() - load_start:.2f}s")

    total_mb = mib(server._total_vram_bytes)
    limit_mb = mib(server.limit_bytes)
    if server.vram_fraction is not None:
        log(
            f"VRAM budget: {server.vram_fraction:.2f} x {total_mb:.1f} MiB = "
            f"{limit_mb:.1f} MiB (PyTorch per-process allocator cap)"
        )
        log(
            "Why a cap: on Windows WDDM the driver silently pages excess VRAM to host RAM "
            "instead of failing (spike: no error up to 6.5 GiB allocated, but prefill slowed "
            "3.85 s -> 137 s). The cap turns that slow-motion failure into the real CUDA "
            "OutOfMemoryError a Linux server hits."
        )
    else:
        log(
            f"No allocator cap: budget = {limit_mb:.1f} MiB GPU total. On Windows WDDM an "
            "OOM may not occur (VRAM is paged to host RAM instead)."
        )
    model_cfg = server.model.config
    log(
        "KV cache formula: 2 (K,V) x "
        f"{model_cfg.num_hidden_layers} layers x "
        f"{model_cfg.num_key_value_heads} KV heads x "
        f"{getattr(model_cfg, 'head_dim', model_cfg.hidden_size // model_cfg.num_attention_heads)} "
        f"head_dim x 2 B = {server.kv_bytes_per_token / 1024:.1f} KiB/token"
    )
    log(f"Weights allocated after load: {mib(server.weights_bytes):.1f} MiB")
    log()

    log("Warmup (excluded from metrics) ...")
    warmup_start = time.perf_counter()
    server.warmup()
    log(f"Warmup done in {time.perf_counter() - warmup_start:.2f}s")
    log()

    workload = build_act1_workload(seed=args.seed, hogs=args.hogs)
    n_baseline = len(workload.requests) - args.hogs
    log(
        f"Workload: {workload.name} | seed={workload.seed} | "
        f"requests={len(workload.requests)} ({n_baseline} baseline + {args.hogs} U10 hogs)"
    )
    hog_prompt = workload.requests[-1].prompt
    hog_tokens = len(server.tokenizer(hog_prompt, add_special_tokens=False)["input_ids"])
    hog_kv_mb = mib(hog_tokens * server.kv_bytes_per_token)
    hogs = [r for r in workload.requests if r.user_id == "U10"]
    log(
        f"U10 hog prompt: {hog_tokens} tokens -> {hog_kv_mb:.1f} MiB KV each; "
        f"{len(hogs)} hogs arrive at t={hogs[0].arrival_s:.2f}..{hogs[-1].arrival_s:.2f} s"
    )
    log()

    header = (
        f"{'request':<14} {'user':<4} {'prompt_tok':>10} {'out_tok':>7} "
        f"{'submit_s':>8} {'queue_s':>7} {'ttft_s':>7} {'tpot_s':>7} {'latency_s':>9} "
        f"{'peak_alloc_MiB':>14}"
    )
    log(header)
    log("-" * len(header))

    run_start = time.perf_counter()
    collector = MetricsCollector(run_start=run_start)
    emitter = EventLog(
        start_time=run_start,
        events_path=out_dir / "events.jsonl",
        telemetry_path=out_dir / "telemetry.jsonl",
    )
    for request in workload.requests:
        emitter.event(
            "ARRIVE",
            request.request_id,
            request.user_id,
            {
                "arrival_s": request.arrival_s,
                "max_tokens": request.max_tokens,
                "prompt_preview": request.prompt[:280],
                "prompt_chars": len(request.prompt),
            },
            t=request.arrival_s,
        )
    server.attach_emitter(emitter)

    httpd = None
    meta = {
        "act": 1,
        "name": workload.name,
        "model_id": config.model_id,
        "dtype": config.dtype,
        "device": config.device,
        "seed": args.seed,
        "vram_fraction": fraction,
        "hogs": args.hogs,
    }
    (out_dir / "meta.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    dashboard_url = None
    if args.dashboard:
        from dashboard.server import start_live_server

        try:
            httpd, dashboard_url = start_live_server(
                emitter,
                port=args.dashboard_port,
                meta=meta,
                open_browser=not args.no_open,
            )
        except OSError as exc:
            log(f"Could not start dashboard on port {args.dashboard_port}: {exc}")
            emitter.close()
            return 1
        log(f"Live dashboard: {dashboard_url}")
        log()

    completed_ids: list[str] = []
    crash = None
    try:
        with (out_dir / "outputs.jsonl").open("w", encoding="utf-8") as outputs_fh:

            def on_result(result: RequestResult) -> None:
                record = collector.record(result)
                log(
                    f"{record.request_id:<14} {record.user_id:<4} "
                    f"{record.prompt_tokens:>10} {record.output_tokens:>7} "
                    f"{record.submitted_s:>8.2f} {record.queue_wait_s:>7.2f} "
                    f"{record.ttft_s:>7.3f} {_fmt(record.tpot_s, 3):>7} "
                    f"{record.latency_s:>9.3f} {record.peak_allocated_mb:>14.1f}"
                )
                outputs_fh.write(
                    json.dumps(
                        {
                            "request_id": result.request.request_id,
                            "user_id": result.request.user_id,
                            "finish_reason": result.finish_reason,
                            "text": result.text,
                        }
                    )
                    + "\n"
                )
                outputs_fh.flush()
                completed_ids.append(record.request_id)

            crash = server.run(workload.requests, on_result=on_result)
    finally:
        emitter.close()
    run_wall_s = time.perf_counter() - run_start

    crash_info = server.crash_summary() if crash is not None else {}
    done = set(completed_ids)
    abandoned = crash.abandoned_requests if crash is not None else []
    admitted = set(server.admitted_ids)
    never_admitted = [r.request_id for r in workload.requests if r.request_id not in admitted]
    unfinished = [r.request_id for r in workload.requests if r.request_id not in done]
    if torch.cuda.is_available():
        peak_allocated_mb = torch.cuda.max_memory_allocated() / 2**20
        peak_reserved_mb = torch.cuda.max_memory_reserved() / 2**20
    else:
        peak_allocated_mb = peak_reserved_mb = 0.0
    summary = {
        "act": 1,
        "name": workload.name,
        "model_id": config.model_id,
        "dtype": config.dtype,
        "device": config.device,
        "seed": args.seed,
        "hogs": args.hogs,
        "vram_fraction": fraction,
        "kv_bytes_per_token": server.kv_bytes_per_token,
        "weights_mb": round(mib(server.weights_bytes), 1),
        "limit_mb": round(mib(server.limit_bytes), 1),
        "total_mb": round(total_mb, 1),
        "outcome": "oom" if crash is not None else "completed",
        "requests_arrived": len(workload.requests),
        "requests_completed": len(collector.records),
        "requests_unfinished": unfinished,
        "requests_abandoned": abandoned,
        "requests_never_admitted": never_admitted,
        **collector.summary(wall_s=run_wall_s),
        "peak_allocated_mb": round(peak_allocated_mb, 1),
        "peak_reserved_mb": round(peak_reserved_mb, 1),
        **crash_info,
    }
    collector.write_run(out_dir, summary)

    log()
    if crash is not None:
        log("OOM CRASH")
        log("-" * 78)
        log(
            f"Failed request .................. {crash.request_id} "
            f"({crash.user_id} · {crash.phase}) at t={crash.t:.2f} s"
        )
        log(
            f"Prompt .......................... {crash.prompt_tokens} prompt tokens -> "
            f"{crash.prompt_kv_mb:.1f} MiB KV"
        )
        log(
            "Allocator at OOM (alloc/res/lim)  "
            f"{crash.allocated_mb:.1f} / {crash.reserved_mb:.1f} / {crash.limit_mb:.1f} MiB "
            f"(GPU total {crash.total_mb:.1f} MiB, {crash.free_mb:.1f} MiB free)"
        )
        log(
            f"Memory held ..................... weights {crash.weights_mb:.1f} MiB + "
            f"{crash.held_requests} other KV caches ({crash.held_tokens} tok = "
            f"{crash.held_kv_mb:.1f} MiB) + this prompt ({crash.prompt_kv_mb:.1f} MiB)"
        )
        log(f"CUDA error ...................... {crash.error}")
        for probe in crash.probes:
            tag = "ok  " if probe["ok"] else "FAIL"
            log(f"  [{tag}] {probe['name']}: {probe['detail']}")
        log(f"Recovery ........................ {crash.recovery.get('message', '')}")
        log(
            f"Completed before crash .......... {len(collector.records)}/{len(workload.requests)}"
            f"; failed: {crash.request_id}"
        )
        log(f"Abandoned in-flight at crash .... {', '.join(abandoned) or 'none'}")
        log(f"Never admitted before crash ..... {', '.join(never_admitted) or 'none'}")
    else:
        log(
            "No OOM: every request completed. On Windows WDDM an uncapped allocator may "
            "page VRAM to host RAM instead of failing; use --vram-fraction 0.6."
        )
    log()

    log("Summary (completed requests)")
    log("-" * len(header))
    log(f"Total wall time ................. {summary['wall_s']:.2f} s")
    log(f"Total prompt tokens ............. {summary['total_prompt_tokens']}")
    log(f"Total output tokens ............. {summary['total_output_tokens']}")
    log(f"Aggregate output tok/s .......... {summary['output_tokens_per_s']:.2f}")
    log(
        "TTFT mean / p50 / p95 (s) ....... "
        f"{_fmt(summary['mean_ttft_s'], 3)} / {_fmt(summary['p50_ttft_s'], 3)} / "
        f"{_fmt(summary['p95_ttft_s'], 3)}"
    )
    log(
        "TPOT mean / p50 / p95 (s) ....... "
        f"{_fmt(summary['mean_tpot_s'], 4)} / {_fmt(summary['p50_tpot_s'], 4)} / "
        f"{_fmt(summary['p95_tpot_s'], 4)}"
    )
    log(
        "Latency mean / p50 / p95 (s) .... "
        f"{_fmt(summary['mean_latency_s'], 3)} / {_fmt(summary['p50_latency_s'], 3)} / "
        f"{_fmt(summary['p95_latency_s'], 3)}"
    )
    log(
        "Peak VRAM alloc / reserved (MiB)  "
        f"{_fmt(summary['peak_allocated_mb'], 1)} / {_fmt(summary['peak_reserved_mb'], 1)}"
    )
    log()
    log(f"Artifacts written to {out_dir}")
    log(
        "  results.csv, summary.json, outputs.jsonl, events.jsonl, "
        "telemetry.jsonl, run.log"
    )
    if httpd is not None:
        log(f"Live dashboard: {dashboard_url} (Ctrl+C to stop)")
    (out_dir / "run.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")

    if httpd is not None:
        try:
            while True:
                time.sleep(0.25)
        except KeyboardInterrupt:
            print("Stopping dashboard.")
            httpd.shutdown()
            httpd.server_close()
    return 2 if crash is not None else 0


if __name__ == "__main__":
    raise SystemExit(main())
