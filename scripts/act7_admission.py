import argparse
import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch

from engine.admission_server import AdmissionServer
from engine.config import EngineConfig
from engine.events import EventLog
from engine.kv import mib
from engine.metrics import MetricsCollector
from engine.request import RequestResult
from sim.workload import (
    ACT7_DEFAULT_TOTAL_BLOCKS,
    ACT7_MAX_PER_USER_QUEUE,
    ACT7_MAX_QUEUE_DEPTH,
    ACT7_STORM_COUNT,
    build_act7_workload,
)

MODE_DESCRIPTIONS = {
    "open": (
        "Open FIFO overload (before): unbounded FIFO queue, no per-user cap, "
        "and ignores U9 cancellation (runs zombie requests to max_tokens)."
    ),
    "guarded": (
        "Guarded admission & fairness (after): bounded queue + per-user rate limit "
        "(fast REJECT on overload), immediate CANCEL block cleanup, and fair scheduling."
    ),
}

COMPARISON_KEYS = [
    ("admitted_count", "Admitted requests", 0),
    ("completed_count", "Completed requests", 0),
    ("cancelled_count", "Cancelled (U9 freed)", 0),
    ("rejected_count", "Rejected (fast-fail)", 0),
    ("peak_queue_depth", "Peak queue depth", 0),
    ("total_steps", "Total GPU steps", 0),
    ("mean_queue_wait_s", "Queue wait mean (s)", 3),
    ("p95_queue_wait_s", "Queue wait p95 (s)", 3),
    ("non_storm_mean_wait_s", "Non-storm wait mean (s)", 3),
    ("mean_latency_s", "Latency mean (s)", 3),
    ("p95_latency_s", "Latency p95 (s)", 3),
    ("wall_s", "Wall time (s)", 2),
    ("peak_used_blocks", "Peak used blocks", 0),
]


def _fmt(value: float | None, digits: int = 2) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Act 7 - admission control, queueing, and fairness"
    )
    parser.add_argument("--model-id", default=EngineConfig.model_id)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--mode", choices=["open", "guarded", "both"], default="both")
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--total-blocks", type=int, default=ACT7_DEFAULT_TOTAL_BLOCKS)
    parser.add_argument("--storm", type=int, default=ACT7_STORM_COUNT)
    parser.add_argument("--max-queue-depth", type=int, default=ACT7_MAX_QUEUE_DEPTH)
    parser.add_argument("--max-per-user-queue", type=int, default=ACT7_MAX_PER_USER_QUEUE)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--dashboard", action="store_true")
    parser.add_argument("--dashboard-port", type=int, default=8765)
    parser.add_argument("--no-open", action="store_true")
    args = parser.parse_args()

    modes = ["open", "guarded"] if args.mode == "both" else [args.mode]
    if args.dashboard and len(modes) > 1:
        print("--dashboard requires a single --mode (open or guarded).")
        return 1

    base = args.out if args.out is not None else ROOT / "runs" / "act7"
    if args.mode == "both":
        out_dirs = {m: base / m for m in modes}
    elif args.out is not None:
        out_dirs = {args.mode: base}
    else:
        out_dirs = {args.mode: base / args.mode}
    for d in out_dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    config = EngineConfig(model_id=args.model_id, seed=args.seed)
    workload = build_act7_workload(seed=args.seed, storm=args.storm)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    model = None
    tokenizer = None
    summaries: dict[str, dict] = {}

    for mode in modes:
        out_dir = out_dirs[mode]
        log_lines: list[str] = []

        def log(message: str = "") -> None:
            print(message, flush=True)
            log_lines.append(message)

        log(
            f"Act 7 - Admission & fairness | mode={mode} | "
            f"queue_cap={args.max_queue_depth} | per_user_cap={args.max_per_user_queue} | "
            f"model={config.model_id}"
        )
        log(MODE_DESCRIPTIONS[mode])
        log()

        if model is None:
            log("Loading model ...")
            t0 = time.perf_counter()
            server = AdmissionServer(
                config,
                mode=mode,
                block_size=args.block_size,
                total_blocks=args.total_blocks,
                max_queue_depth=args.max_queue_depth,
                max_per_user_queue=args.max_per_user_queue,
            )
            model, tokenizer = server.model, server.tokenizer
            log(f"Model loaded in {time.perf_counter() - t0:.2f}s")
        else:
            log("Using the already-loaded model.")
            server = AdmissionServer(
                config,
                mode=mode,
                block_size=args.block_size,
                total_blocks=args.total_blocks,
                max_queue_depth=args.max_queue_depth,
                max_per_user_queue=args.max_per_user_queue,
                model=model,
                tokenizer=tokenizer,
            )
        log()

        server.warmup()
        header = (
            f"{'request':<14} {'user':<4} {'status':<10} {'prompt_tok':>10} {'out_tok':>7} "
            f"{'wait_s':>7} {'ttft_s':>7} {'latency_s':>9}"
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
            "act": 7,
            "name": workload.name,
            "model_id": config.model_id,
            "dtype": config.dtype,
            "device": config.device,
            "seed": args.seed,
            "admission_mode": mode,
            "block_size": args.block_size,
            "total_blocks": args.total_blocks,
        }
        (out_dir / "meta.json").write_text(
            json.dumps(meta, indent=2) + "\n", encoding="utf-8"
        )
        dashboard_url = None
        if args.dashboard:
            from dashboard.server import start_live_server

            httpd, dashboard_url = start_live_server(
                emitter,
                port=args.dashboard_port,
                meta=meta,
                open_browser=not args.no_open,
            )
            log(f"Live dashboard: {dashboard_url}")

        results: list[RequestResult] = []

        def on_result(result: RequestResult) -> None:
            collector.record(result)
            results.append(result)
            wait_s = max(0.0, (result.submitted_at - run_start) - result.request.arrival_s)
            ttft = result.first_token_at - result.submitted_at
            latency = result.finished_at - result.submitted_at
            log(
                f"{result.request.request_id:<14} {result.request.user_id:<4} "
                f"{result.finish_reason:<10} {result.prompt_tokens:>10} {result.output_tokens:>7} "
                f"{wait_s:>7.2f} {ttft:>7.3f} {latency:>9.3f}"
            )

        server.run(list(workload.requests), on_result=on_result)
        wall_s = time.perf_counter() - run_start
        emitter.close()

        summary = collector.summary(wall_s)
        stats = server.stats()
        summary["wall_s"] = wall_s
        summary.update(stats)
        summaries[mode] = summary

        with (out_dir / "results.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(
                ["request_id", "user_id", "finish_reason", "prompt_tokens", "output_tokens", "ttft_s", "latency_s"]
            )
            for r in results:
                writer.writerow(
                    [
                        r.request.request_id,
                        r.request.user_id,
                        r.finish_reason,
                        r.prompt_tokens,
                        r.output_tokens,
                        round(r.first_token_at - r.submitted_at, 6),
                        round(r.finished_at - r.submitted_at, 6),
                    ]
                )
        (out_dir / "summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )

        log()
        log(
            f"Admitted / Completed / Cancel / Reject  "
            f"{stats['admitted_count']} / {stats['completed_count']} / "
            f"{stats['cancelled_count']} / {stats['rejected_count']}"
        )
        log(
            f"Peak queue / Non-storm wait ..... {stats['peak_queue_depth']} / "
            f"{_fmt(stats['non_storm_mean_wait_s'], 3)} s"
        )
        log(f"Total GPU steps / Wall time ..... {stats['total_steps']} / {wall_s:.2f} s")
        log(f"Artifacts written to {out_dir}")
        (out_dir / "run.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")

        del server.pool
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if httpd is not None:
            log(f"Live dashboard: {dashboard_url} (Ctrl+C to stop)")
            try:
                while True:
                    time.sleep(0.5)
            except KeyboardInterrupt:
                httpd.shutdown()

    if len(modes) == 2:
        o_s, g_s = summaries["open"], summaries["guarded"]
        comparison = {
            "seed": args.seed,
            "storm": args.storm,
            "max_queue_depth": args.max_queue_depth,
            "max_per_user_queue": args.max_per_user_queue,
            "open": o_s,
            "guarded": g_s,
        }
        (base / "comparison.json").write_text(
            json.dumps(comparison, indent=2) + "\n", encoding="utf-8"
        )
        print()
        print("Before / after (open FIFO overload -> guarded admission & fairness)")
        print(f"{'metric':<28} {'open':>10} {'guarded':>10} {'delta':>10}")
        print("-" * 62)
        for key, label, digits in COMPARISON_KEYS:
            a, b = o_s.get(key), g_s.get(key)
            delta = "n/a" if a is None or b is None else f"{b - a:+.{digits}f}"
            print(f"{label:<28} {_fmt(a, digits):>10} {_fmt(b, digits):>10} {delta:>10}")
        print()
        print(f"Comparison written to {base / 'comparison.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
