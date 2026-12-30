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
from engine.metrics import MetricsCollector
from engine.model_runner import ModelRunner
from engine.request import Request
from sim.workload import build_act0_workload


def _fmt(value: float | None, digits: int = 2) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Act 0 - innocent naive baseline")
    parser.add_argument("--model-id", default=EngineConfig.model_id)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "act0")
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
        print(message)
        log_lines.append(message)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    config = EngineConfig(model_id=args.model_id, seed=args.seed)
    log(
        f"Act 0 - Innocent baseline | model={config.model_id} | "
        f"dtype={config.dtype} | device={config.device}"
    )
    log("Naive loop: one request at a time, no scheduler, no batching, no KV pool.")
    log()
    log("Loading model ...")
    load_start = time.perf_counter()
    runner = ModelRunner(config)
    log(f"Model loaded in {time.perf_counter() - load_start:.2f}s")
    log()

    log("Warmup (excluded from metrics) ...")
    warmup_start = time.perf_counter()
    runner.generate(Request("warmup-000", "warmup", "Hello", max_tokens=4, arrival_s=0.0))
    log(f"Warmup done in {time.perf_counter() - warmup_start:.2f}s")
    log()

    workload = build_act0_workload(seed=args.seed)
    log(
        f"Workload: {workload.name} | seed={workload.seed} | "
        f"requests={len(workload.requests)}"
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
    runner.emitter = emitter

    httpd = None
    meta = {
        "act": 0,
        "name": workload.name,
        "model_id": config.model_id,
        "dtype": config.dtype,
        "device": config.device,
        "seed": args.seed,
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

    try:
        with (out_dir / "outputs.jsonl").open("w", encoding="utf-8") as outputs_fh:
            for request in workload.requests:
                target = run_start + request.arrival_s
                sleep_for = target - time.perf_counter()
                if sleep_for > 0:
                    time.sleep(sleep_for)
                submitted_at = time.perf_counter()
                emitter.event(
                    "ADMIT",
                    request.request_id,
                    request.user_id,
                    {"max_tokens": request.max_tokens},
                    t=submitted_at - run_start,
                )
                result = runner.generate(request, submitted_at=submitted_at)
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
                            "request_id": request.request_id,
                            "user_id": request.user_id,
                            "finish_reason": result.finish_reason,
                            "text": result.text,
                        }
                    )
                    + "\n"
                )
    finally:
        emitter.close()
    run_wall_s = time.perf_counter() - run_start

    summary = {
        "act": 0,
        "name": workload.name,
        "model_id": config.model_id,
        "dtype": config.dtype,
        "device": config.device,
        "seed": args.seed,
        **collector.summary(wall_s=run_wall_s),
    }
    collector.write_run(out_dir, summary)

    log()
    log("Summary")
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
        "Queue wait mean / max (s) ....... "
        f"{_fmt(summary['mean_queue_wait_s'], 3)} / {_fmt(summary['max_queue_wait_s'], 3)}"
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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
