"""Finale — Unified Serving Engine combining Acts 2–7 on the full cast (U1–U12)."""

import argparse
import csv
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
from engine.request import Request, RequestResult
from engine.unified_server import UnifiedServer
from sim.users import build_prompt, build_u3_bomb_prompt


def build_finale_workload(seed: int = 0) -> list[Request]:
    """Full-cast stress workload hitting every act's bottleneck in one run."""
    requests = [
        Request("req-000-U1", "U1", build_prompt("U1", seed), max_tokens=24, arrival_s=0.0),
        Request("req-001-U2", "U2", build_prompt("U2", seed), max_tokens=48, arrival_s=0.05),
        Request("req-002-U4", "U4", build_prompt("U8", seed, index=0), max_tokens=20, arrival_s=0.10),
        Request("req-003-U6", "U6", build_prompt("U6", seed), max_tokens=24, arrival_s=0.15),
        Request(
            "req-004-U9", "U9", build_prompt("U9", seed), max_tokens=48, arrival_s=0.20,
            cancel_after_tokens=4,
        ),
        # Shared-prefix twins & reconnector (Act 6)
        Request("req-005-U8", "U8", build_prompt("U8", seed, index=1), max_tokens=20, arrival_s=0.30),
        Request("req-006-U8", "U8", build_prompt("U8", seed, index=2), max_tokens=20, arrival_s=0.40),
        Request("req-007-U11", "U11", build_prompt("U11", seed), max_tokens=20, arrival_s=0.50),
        # Long prompt bomb mid-decode (Act 3 + tight pool pressure for Acts 5/6)
        Request("req-008-U3", "U3", build_u3_bomb_prompt(seed=seed, doc_count=72), max_tokens=16, arrival_s=0.55),
    ]
    # Retry storm behind normal traffic (Act 7)
    for i in range(6):
        requests.append(
            Request(
                f"req-{9 + i:03d}-U12", "U12", build_prompt("U12", seed, index=i),
                max_tokens=20, arrival_s=0.60 + i * 0.04,
            )
        )
    return requests


def main() -> int:
    parser = argparse.ArgumentParser(description="Finale - unified serving engine (Acts 2-7)")
    parser.add_argument("--model-id", default=EngineConfig.model_id)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--total-blocks", type=int, default=320)
    parser.add_argument("--chunk-size", type=int, default=256)
    parser.add_argument("--max-active", type=int, default=6)
    parser.add_argument("--max-queue-depth", type=int, default=6)
    parser.add_argument("--max-per-user-queue", type=int, default=2)
    parser.add_argument("--no-triton", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--dashboard", action="store_true")
    parser.add_argument("--dashboard-port", type=int, default=8765)
    parser.add_argument("--no-open", action="store_true")
    args = parser.parse_args()

    out_dir = args.out if args.out is not None else ROOT / "runs" / "finale"
    out_dir.mkdir(parents=True, exist_ok=True)
    config = EngineConfig(model_id=args.model_id, seed=args.seed)
    requests = build_finale_workload(seed=args.seed)

    log_lines: list[str] = []

    def log(msg: str = "") -> None:
        print(msg, flush=True)
        log_lines.append(msg)

    log(
        f"Finale - Unified Serving Engine | pool={args.total_blocks}x{args.block_size} | "
        f"chunk={args.chunk_size} | model={config.model_id}"
    )
    server = UnifiedServer(
        config,
        block_size=args.block_size,
        total_blocks=args.total_blocks,
        chunk_size=args.chunk_size,
        max_active=args.max_active,
        max_queue_depth=args.max_queue_depth,
        max_per_user_queue=args.max_per_user_queue,
        use_triton=not args.no_triton,
    )
    log(
        f"Triton PagedAttention: {'ENABLED' if server.use_triton else 'CPU/PyTorch fallback'} | "
        f"Weights: {mib(server.weights_bytes):.1f} MiB | Pool: {mib(server.pool.pool_bytes):.1f} MiB"
    )
    log("Warmup (excluded from metrics) ...")
    server.warmup()
    log()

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
    for request in requests:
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
        "act": "finale",
        "name": "unified_engine",
        "model_id": config.model_id,
        "dtype": config.dtype,
        "device": config.device,
        "seed": args.seed,
        "unified": True,
        "block_size": args.block_size,
        "total_blocks": args.total_blocks,
        "chunk_size": args.chunk_size,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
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

    server.run(requests, on_result=on_result)
    wall_s = time.perf_counter() - run_start
    emitter.close()

    summary = collector.summary(wall_s)
    stats = server.stats()
    summary["wall_s"] = wall_s
    summary.update(stats)

    with (out_dir / "results.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["request_id", "user_id", "finish_reason", "prompt_tokens", "output_tokens", "ttft_s", "latency_s"])
        for r in results:
            writer.writerow([
                r.request.request_id, r.request.user_id, r.finish_reason,
                r.prompt_tokens, r.output_tokens,
                round(r.first_token_at - r.submitted_at, 6),
                round(r.finished_at - r.submitted_at, 6),
            ])
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    log()
    log(f"Admitted / Completed / Cancel / Reject  {stats['admitted_count']} / {stats['completed_count']} / {stats['cancelled_count']} / {stats['rejected_count']}")
    log(f"Prefill steps / Max step ms ..... {stats['prefill_steps']} / {stats['max_prefill_step_ms']:.1f} ms")
    log(f"Prefill compute saved ........... {stats['prefill_saved_ratio'] * 100:.1f} % ({stats['hits']} hits, {stats['matched_tokens']} tok matched, {stats['evictions']} LRU evictions)")
    log(f"Preemptions / Resumes (swap) .... {stats['preemptions']} / {stats['resumes']}")
    log(f"Peak used blocks / queue depth .. {stats['peak_used_blocks']}/{stats['total_blocks']} | queue {stats['peak_queue_depth']}")
    log(f"Peak VRAM alloc / reserved (MiB)  {summary['peak_allocated_mb']:.1f} / {summary['peak_reserved_mb']:.1f}")
    log(f"Wall time / Output tok/s ........ {wall_s:.2f} s / {summary['output_tokens_per_s']:.2f}")
    log(f"Artifacts written to {out_dir}")
    (out_dir / "run.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")

    if httpd is not None:
        log(f"Live dashboard: {dashboard_url} (Ctrl+C to stop)")
        try:
            while True:
                time.sleep(0.5)
        except KeyboardInterrupt:
            httpd.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
