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
from engine.paged_server import PagedServer
from engine.request import RequestResult
from sim.workload import ACT4_BURST_COUNT, build_act4_workload

MODE_DESCRIPTIONS = {
    "contiguous": (
        "Contiguous padded KV (before): store active requests in one left-padded "
        "DynamicCache grid (copied with torch.cat on every join/leave). Short requests "
        "carry empty padding up to the longest sequence in the batch."
    ),
    "paged": (
        "Paged KV pool (pure PyTorch): pre-allocate a fixed-size BlockPool indexed by "
        "per-request BlockTables. Zero padding waste, but gathers blocks in Python per step."
    ),
    "paged_triton": (
        "Paged KV pool + fused Triton PagedAttention kernel: batched decode reads "
        "scattered blocks directly from k_pool/v_pool with zero copies."
    ),
}

COMPARISON_KEYS = [
    ("peak_real_tokens", "Peak real KV tokens", 0),
    ("peak_reserved_tokens", "Peak reserved KV tokens", 0),
    ("peak_waste_tokens", "Peak wasted KV tokens", 0),
    ("kv_waste_ratio", "KV waste ratio", 3),
    ("peak_real_kv_mb", "Peak real KV (MiB)", 1),
    ("peak_reserved_kv_mb", "Peak reserved KV (MiB)", 1),
    ("peak_waste_kv_mb", "Peak wasted KV (MiB)", 1),
    ("copy_ops", "Cache torch.cat copies", 0),
    ("peak_allocated_mb", "Peak VRAM allocated (MiB)", 1),
    ("peak_reserved_mb", "Peak VRAM reserved (MiB)", 1),
    ("wall_s", "Wall time (s)", 2),
    ("output_tokens_per_s", "Output tok/s", 2),
]


def _fmt(value: float | None, digits: int = 2) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Act 4 - paged KV cache")
    parser.add_argument("--model-id", default=EngineConfig.model_id)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--mode",
        choices=["contiguous", "paged", "paged_triton", "both", "all"],
        default="both",
    )
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--total-blocks", type=int, default=512)
    parser.add_argument("--burst", type=int, default=ACT4_BURST_COUNT)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--dashboard", action="store_true")
    parser.add_argument("--dashboard-port", type=int, default=8765)
    parser.add_argument("--no-open", action="store_true")
    args = parser.parse_args()

    if args.mode == "all":
        modes = ["contiguous", "paged", "paged_triton"]
    elif args.mode == "both":
        modes = ["contiguous", "paged"]
    else:
        modes = [args.mode]
    if args.dashboard and len(modes) > 1:
        print("--dashboard requires a single --mode (contiguous, paged, or paged_triton).")
        return 1

    base = args.out if args.out is not None else ROOT / "runs" / "act4"
    if len(modes) > 1:
        out_dirs = {m: base / m for m in modes}
    elif args.out is not None:
        out_dirs = {args.mode: base}
    else:
        out_dirs = {args.mode: base / args.mode}
    for d in out_dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    config = EngineConfig(model_id=args.model_id, seed=args.seed)
    workload = build_act4_workload(seed=args.seed, burst=args.burst)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    model = None
    tokenizer = None
    summaries: dict[str, dict] = {}
    outputs_by_mode: dict[str, dict[str, str]] = {}

    for mode in modes:
        out_dir = out_dirs[mode]
        log_lines: list[str] = []

        def log(message: str = "") -> None:
            print(message, flush=True)
            log_lines.append(message)

        log(
            f"Act 4 - Paged KV cache | mode={mode} | block_size={args.block_size} | "
            f"total_blocks={args.total_blocks} | model={config.model_id} | "
            f"dtype={config.dtype} | device={config.device}"
        )
        log(MODE_DESCRIPTIONS[mode])
        log()

        load_start = time.perf_counter()
        if model is None:
            log("Loading model ...")
            server = PagedServer(
                config,
                mode=mode,
                block_size=args.block_size,
                total_blocks=args.total_blocks,
            )
            model, tokenizer = server.model, server.tokenizer
            log(f"Model loaded in {time.perf_counter() - load_start:.2f}s")
            log(
                f"KV bytes/token: {server.kv_bytes_per_token / 1024:.1f} KiB | "
                f"Weights allocated: {mib(server.weights_bytes):.1f} MiB"
            )
        else:
            log("Using the already-loaded model.")
            server = PagedServer(
                config,
                mode=mode,
                block_size=args.block_size,
                total_blocks=args.total_blocks,
                model=model,
                tokenizer=tokenizer,
            )
        if server.pool is not None:
            log(
                f"BlockPool: {server.pool.total_blocks} blocks x "
                f"{server.pool.block_size} tok = "
                f"{server.pool.total_blocks * server.pool.block_size} tok capacity "
                f"({mib(server.pool.pool_bytes):.1f} MiB pre-allocated)"
            )
        log()

        log("Warmup (excluded from metrics) ...")
        warmup_start = time.perf_counter()
        server.warmup()
        log(f"Warmup done in {time.perf_counter() - warmup_start:.2f}s")
        log()

        log(
            f"Workload: {workload.name} | seed={workload.seed} | "
            f"requests={len(workload.requests)} (U1-U5 + {args.burst} U7 burst)"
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
            "act": 4,
            "name": workload.name,
            "model_id": config.model_id,
            "dtype": config.dtype,
            "device": config.device,
            "seed": args.seed,
            "kv_mode": mode,
            "block_size": args.block_size,
            "total_blocks": args.total_blocks,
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

        def on_result(result: RequestResult) -> None:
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
        stats = server.kv_stats()
        summary["wall_s"] = wall_s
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
                            (r.finished_at - r.first_token_at) / (r.output_tokens - 1), 6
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
        log("KV Accounting")
        log("-" * len(header))
        log(f"Peak real KV tokens / MiB ....... {stats['peak_real_tokens']} / {stats['peak_real_kv_mb']:.1f}")
        log(f"Peak reserved KV tokens / MiB ... {stats['peak_reserved_tokens']} / {stats['peak_reserved_kv_mb']:.1f}")
        log(
            f"Peak wasted KV tokens / MiB ..... {stats['peak_waste_tokens']} / "
            f"{stats['peak_waste_kv_mb']:.1f} ({stats['kv_waste_ratio'] * 100:.1f} %)"
        )
        log(f"Cache torch.cat copies .......... {stats['copy_ops']}")
        if stats["total_blocks"] is not None:
            log(
                f"BlockPool peak used / total ..... {stats['peak_used_blocks']} / "
                f"{stats['total_blocks']} blocks ({stats['pool_mb']:.1f} MiB pool)"
            )
            log(f"KV_ALLOC / KV_FREE events ....... {stats['alloc_events']} / {stats['free_events']}")
        log(
            f"Peak VRAM alloc / reserved (MiB)  "
            f"{_fmt(summary['peak_allocated_mb'], 1)} / {_fmt(summary['peak_reserved_mb'], 1)}"
        )
        log(f"Wall time / Output tok/s ........ {wall_s:.2f} s / {_fmt(summary['output_tokens_per_s'], 2)}")
        log()
        log(f"Artifacts written to {out_dir}")
        (out_dir / "run.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")

        if server.pool is not None:
            del server.pool
            server.pool = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if httpd is not None:
            log(f"Live dashboard: {dashboard_url} (Ctrl+C to stop)")
            try:
                while True:
                    time.sleep(0.5)
            except KeyboardInterrupt:
                httpd.shutdown()

    if len(modes) >= 2:
        (base / "comparison.json").write_text(
            json.dumps(
                {
                    "seed": args.seed,
                    "block_size": args.block_size,
                    "total_blocks": args.total_blocks,
                    "burst": args.burst,
                    **{m: summaries[m] for m in modes},
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print()
        print(f"Comparison (B={args.block_size})")
        hdr = f"{'metric':<30}" + "".join(f" {m:>13}" for m in modes)
        print(hdr)
        print("-" * len(hdr))
        for key, label, digits in COMPARISON_KEYS:
            row = f"{label:<30}" + "".join(f" {_fmt(summaries[m].get(key), digits):>13}" for m in modes)
            print(row)
        print()
        print(f"Comparison written to {base / 'comparison.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
