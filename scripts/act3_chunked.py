import argparse
import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch

from engine.chunked_server import ChunkedPrefillServer
from engine.config import EngineConfig
from engine.events import EventLog
from engine.kv import mib
from engine.metrics import MetricsCollector
from engine.request import RequestResult
from sim.workload import ACT3_BOMB_ARRIVAL_S, ACT3_BOMB_DOCS, build_act3_workload

MODE_DESCRIPTIONS = {
    "full": (
        "Full prefill (before): when U3 arrives with a large prompt while other users "
        "are decoding, prefill runs in one exclusive forward pass, stalling every active "
        "decode stream until the entire prompt is processed."
    ),
    "chunked": (
        "Chunked prefill (after): split long prompts into chunk_size-token chunks and "
        "interleave one batched decode tick after every chunk so active users keep "
        "receiving tokens smoothly."
    ),
}

COMPARISON_KEYS = [
    ("wall_s", "Wall time (s)", 2),
    ("output_tokens_per_s", "Output tok/s", 2),
    ("prefill_steps", "Prefill steps/chunks", 0),
    ("decode_steps", "Decode steps", 0),
    ("total_steps", "Total GPU steps", 0),
    ("max_prefill_step_ms", "Max prefill step (ms)", 1),
    ("max_decode_step_ms", "Max decode step (ms)", 1),
    ("mean_itl_s", "ITL mean (s)", 4),
    ("p50_itl_s", "ITL p50 (s)", 4),
    ("p95_itl_s", "ITL p95 (s)", 4),
    ("p99_itl_s", "ITL p99 (s)", 4),
    ("max_itl_s", "ITL max (s)", 4),
    ("u3_ttft_s", "U3 TTFT (s)", 3),
    ("mean_ttft_s", "TTFT mean (s)", 3),
    ("mean_tpot_s", "TPOT mean (s)", 4),
    ("peak_allocated_mb", "Peak VRAM allocated (MiB)", 1),
    ("peak_reserved_mb", "Peak VRAM reserved (MiB)", 1),
]


def _fmt(value: float | None, digits: int = 2) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Act 3 - chunked prefill")
    parser.add_argument("--model-id", default=EngineConfig.model_id)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--mode",
        choices=["full", "chunked", "both"],
        default="both",
        help="Prefill mode to run; 'both' runs full then chunked and compares.",
    )
    parser.add_argument("--chunk-size", type=int, default=256)
    parser.add_argument("--bomb-docs", type=int, default=ACT3_BOMB_DOCS)
    parser.add_argument("--bomb-arrival-s", type=float, default=ACT3_BOMB_ARRIVAL_S)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument(
        "--dashboard",
        action="store_true",
        help="Serve the live dashboard for a single-mode run and stay open until Ctrl+C.",
    )
    parser.add_argument("--dashboard-port", type=int, default=8765)
    parser.add_argument(
        "--no-open", action="store_true", help="Do not open the browser automatically."
    )
    args = parser.parse_args()

    modes = ["full", "chunked"] if args.mode == "both" else [args.mode]
    if args.dashboard and len(modes) > 1:
        print("--dashboard requires a single --mode (full or chunked).")
        return 1

    base = args.out if args.out is not None else ROOT / "runs" / "act3"
    if args.mode == "both":
        out_dirs = {mode: base / mode for mode in modes}
    elif args.out is not None:
        out_dirs = {args.mode: base}
    else:
        out_dirs = {args.mode: base / args.mode}
    for out_dir in out_dirs.values():
        out_dir.mkdir(parents=True, exist_ok=True)

    config = EngineConfig(model_id=args.model_id, seed=args.seed)
    workload = build_act3_workload(
        seed=args.seed,
        bomb_docs=args.bomb_docs,
        bomb_arrival_s=args.bomb_arrival_s,
    )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    model = None
    tokenizer = None
    summaries: dict[str, dict] = {}
    outputs_by_mode: dict[str, dict[str, str]] = {}

    for mode in modes:
        out_dir = out_dirs[mode]
        chunk_size = None if mode == "full" else args.chunk_size
        log_lines: list[str] = []

        def log(message: str = "") -> None:
            print(message, flush=True)
            log_lines.append(message)

        log(
            f"Act 3 - Chunked prefill | mode={mode} | chunk_size={chunk_size} | "
            f"model={config.model_id} | dtype={config.dtype} | device={config.device}"
        )
        log(MODE_DESCRIPTIONS[mode])
        log()

        load_start = time.perf_counter()
        if model is None:
            log("Loading model ...")
            server = ChunkedPrefillServer(config, chunk_size=chunk_size)
            model, tokenizer = server.model, server.tokenizer
            log(f"Model loaded in {time.perf_counter() - load_start:.2f}s")
            log(
                f"KV bytes/token: {server.kv_bytes_per_token / 1024:.1f} KiB | "
                f"Weights allocated: {mib(server.weights_bytes):.1f} MiB"
            )
        else:
            log("Using the already-loaded model.")
            server = ChunkedPrefillServer(
                config,
                chunk_size=chunk_size,
                model=model,
                tokenizer=tokenizer,
            )
        log()

        log("Warmup (excluded from metrics) ...")
        warmup_start = time.perf_counter()
        server.warmup()
        log(f"Warmup done in {time.perf_counter() - warmup_start:.2f}s")
        log()

        log(
            f"Workload: {workload.name} | seed={workload.seed} | "
            f"requests={len(workload.requests)} (U1/U2/U4/U5 + U3 bomb docs={args.bomb_docs} "
            f"at t={args.bomb_arrival_s:.2f} s)"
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
            "act": 3,
            "name": workload.name,
            "model_id": config.model_id,
            "dtype": config.dtype,
            "device": config.device,
            "seed": args.seed,
            "mode": mode,
            "chunk_size": chunk_size,
            "bomb_docs": args.bomb_docs,
            "bomb_arrival_s": args.bomb_arrival_s,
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
                log(f"Live dashboard: {dashboard_url}")
            except OSError as exc:
                log(f"Could not start dashboard on port {args.dashboard_port}: {exc}")
                emitter.close()
                return 1

        results: list[RequestResult] = []
        outputs_map: dict[str, str] = {}
        u3_ttft_s: float | None = None

        def on_result(result: RequestResult) -> None:
            nonlocal u3_ttft_s
            collector.record(result)
            results.append(result)
            outputs_map[result.request.request_id] = result.text
            ttft = result.first_token_at - result.submitted_at
            latency = result.finished_at - result.submitted_at
            tpot = (
                (result.finished_at - result.first_token_at) / (result.output_tokens - 1)
                if result.output_tokens > 1
                else None
            )
            if result.request.user_id == "U3":
                u3_ttft_s = ttft
            log(
                f"{result.request.request_id:<14} {result.request.user_id:<4} "
                f"{result.prompt_tokens:>10} {result.output_tokens:>7} "
                f"{result.submitted_at - run_start:>8.2f} "
                f"{result.submitted_at - run_start - result.request.arrival_s:>7.2f} "
                f"{ttft:>7.3f} {_fmt(tpot, 3):>7} "
                f"{latency:>9.3f} {mib(result.peak_allocated_bytes):>14.1f}"
            )

        server.run(list(workload.requests), on_result=on_result)
        wall_s = time.perf_counter() - run_start
        emitter.close()

        summary = collector.summary(wall_s)
        stats = server.scheduler_stats()
        summary["mode"] = mode
        summary["chunk_size"] = chunk_size
        summary["wall_s"] = wall_s
        summary["u3_ttft_s"] = u3_ttft_s
        summary.update(stats)
        summaries[mode] = summary
        outputs_by_mode[mode] = outputs_map

        with (out_dir / "results.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(
                [
                    "request_id",
                    "user_id",
                    "prompt_tokens",
                    "output_tokens",
                    "submit_s",
                    "queue_wait_s",
                    "ttft_s",
                    "tpot_s",
                    "latency_s",
                    "finish_reason",
                    "peak_allocated_mb",
                    "peak_reserved_mb",
                ]
            )
            for r in results:
                writer.writerow(
                    [
                        r.request.request_id,
                        r.request.user_id,
                        r.prompt_tokens,
                        r.output_tokens,
                        round(r.submitted_at - run_start, 6),
                        round(r.submitted_at - run_start - r.request.arrival_s, 6),
                        round(r.first_token_at - r.submitted_at, 6),
                        ""
                        if r.output_tokens <= 1
                        else round(
                            (r.finished_at - r.first_token_at) / (r.output_tokens - 1),
                            6,
                        ),
                        round(r.finished_at - r.submitted_at, 6),
                        r.finish_reason,
                        round(mib(r.peak_allocated_bytes), 1),
                        round(mib(r.peak_reserved_bytes), 1),
                    ]
                )
        (out_dir / "outputs.jsonl").write_text(
            "\n".join(
                json.dumps(
                    {
                        "request_id": r.request.request_id,
                        "user_id": r.request.user_id,
                        "text": r.text,
                    }
                )
                for r in results
            )
            + "\n",
            encoding="utf-8",
        )
        (out_dir / "summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )

        log()
        log("Summary")
        log("-" * len(header))
        log(f"Total wall time ................. {summary['wall_s']:.2f} s")
        log(f"Total prompt tokens ............. {summary['total_prompt_tokens']}")
        log(f"Total output tokens ............. {summary['total_output_tokens']}")
        log(f"Aggregate output tok/s .......... {_fmt(summary['output_tokens_per_s'], 2)}")
        log(
            f"Prefill steps / chunks .......... {stats['prefill_steps']} / "
            f"{stats['prefill_chunks']} (max step {stats['max_prefill_step_ms']:.1f} ms)"
        )
        log(
            f"Decode steps .................... {stats['decode_steps']} "
            f"(max step {stats['max_decode_step_ms']:.1f} ms)"
        )
        log(
            f"ITL mean / p50 / p95 / p99 / max  "
            f"{_fmt(stats['mean_itl_s'], 4)} / {_fmt(stats['p50_itl_s'], 4)} / "
            f"{_fmt(stats['p95_itl_s'], 4)} / {_fmt(stats['p99_itl_s'], 4)} / "
            f"{_fmt(stats['max_itl_s'], 4)} s"
        )
        log(f"U3 TTFT ......................... {_fmt(u3_ttft_s, 3)} s")
        log(
            f"Peak VRAM alloc / reserved (MiB)  "
            f"{_fmt(summary['peak_allocated_mb'], 1)} / {_fmt(summary['peak_reserved_mb'], 1)}"
        )
        log()
        log(f"Artifacts written to {out_dir}")
        (out_dir / "run.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")

        if httpd is not None:
            log(f"Live dashboard: {dashboard_url} (Ctrl+C to stop)")
            try:
                while True:
                    time.sleep(0.5)
            except KeyboardInterrupt:
                httpd.shutdown()

    if len(modes) == 2:
        full_s, chunk_s = summaries["full"], summaries["chunked"]
        matched = sum(
            1
            for rid, text in outputs_by_mode["full"].items()
            if outputs_by_mode["chunked"].get(rid) == text
        )
        total = len(outputs_by_mode["full"])
        comparison = {
            "seed": args.seed,
            "chunk_size": args.chunk_size,
            "bomb_docs": args.bomb_docs,
            "bomb_arrival_s": args.bomb_arrival_s,
            "full": full_s,
            "chunked": chunk_s,
            "outputs_matched": matched,
            "outputs_total": total,
        }
        (base / "comparison.json").write_text(
            json.dumps(comparison, indent=2) + "\n", encoding="utf-8"
        )
        print()
        print(f"Before / after (full prefill -> chunked prefill {args.chunk_size} tok)")
        print(f"{'metric':<32} {'full':>10} {'chunked':>10} {'delta':>10}")
        print("-" * 66)
        for key, label, digits in COMPARISON_KEYS:
            a, b = full_s.get(key), chunk_s.get(key)
            delta = (
                "n/a" if a is None or b is None else f"{b - a:+.{digits}f}"
            )
            print(f"{label:<32} {_fmt(a, digits):>10} {_fmt(b, digits):>10} {delta:>10}")
        print()
        print(f"Outputs match (chunked vs full): {matched}/{total}")
        print(f"Comparison written to {base / 'comparison.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
