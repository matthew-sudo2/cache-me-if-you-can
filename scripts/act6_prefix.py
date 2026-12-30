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
from engine.prefix_server import PrefixServer
from engine.request import RequestResult
from sim.workload import ACT6_DEFAULT_TOTAL_BLOCKS, ACT6_TWIN_COUNT, build_act6_workload

MODE_DESCRIPTIONS = {
    "none": (
        "No prefix cache (before): every request prefills its full prompt from scratch "
        "and stores its own independent KV blocks."
    ),
    "radix": (
        "Radix prefix cache (after): full prompt blocks are indexed by cumulative token "
        "hash; matching prefixes share physical KV blocks by refcount and only prefill the suffix."
    ),
}

COMPARISON_KEYS = [
    ("total_prompt_tokens", "Total prompt tokens", 0),
    ("prefilled_tokens", "Actually prefilled tokens", 0),
    ("prefill_saved_ratio", "Prefill compute saved", 3),
    ("hits", "Prefix cache hits", 0),
    ("matched_blocks", "Matched prefix blocks", 0),
    ("matched_tokens", "Matched prefix tokens", 0),
    ("evictions", "LRU prefix evictions", 0),
    ("peak_used_blocks", "Peak used blocks", 0),
    ("mean_ttft_s", "TTFT mean (s)", 3),
    ("p95_ttft_s", "TTFT p95 (s)", 3),
    ("wall_s", "Wall time (s)", 2),
    ("output_tokens_per_s", "Output tok/s", 2),
    ("peak_allocated_mb", "Peak VRAM allocated (MiB)", 1),
]


def _fmt(value: float | None, digits: int = 2) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Act 6 - prefix / radix cache")
    parser.add_argument("--model-id", default=EngineConfig.model_id)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--mode", choices=["none", "radix", "both"], default="both")
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--total-blocks", type=int, default=ACT6_DEFAULT_TOTAL_BLOCKS)
    parser.add_argument("--twins", type=int, default=ACT6_TWIN_COUNT)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--dashboard", action="store_true")
    parser.add_argument("--dashboard-port", type=int, default=8765)
    parser.add_argument("--no-open", action="store_true")
    args = parser.parse_args()

    modes = ["none", "radix"] if args.mode == "both" else [args.mode]
    if args.dashboard and len(modes) > 1:
        print("--dashboard requires a single --mode (none or radix).")
        return 1

    base = args.out if args.out is not None else ROOT / "runs" / "act6"
    if args.mode == "both":
        out_dirs = {m: base / m for m in modes}
    elif args.out is not None:
        out_dirs = {args.mode: base}
    else:
        out_dirs = {args.mode: base / args.mode}
    for d in out_dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    config = EngineConfig(model_id=args.model_id, seed=args.seed)
    workload = build_act6_workload(seed=args.seed, twins=args.twins)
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
            f"Act 6 - Prefix / Radix cache | mode={mode} | "
            f"pool={args.total_blocks}x{args.block_size} tok | "
            f"model={config.model_id} | dtype={config.dtype}"
        )
        log(MODE_DESCRIPTIONS[mode])
        log()

        if model is None:
            log("Loading model ...")
            t0 = time.perf_counter()
            server = PrefixServer(
                config,
                mode=mode,
                block_size=args.block_size,
                total_blocks=args.total_blocks,
            )
            model, tokenizer = server.model, server.tokenizer
            log(f"Model loaded in {time.perf_counter() - t0:.2f}s")
        else:
            log("Using the already-loaded model.")
            server = PrefixServer(
                config,
                mode=mode,
                block_size=args.block_size,
                total_blocks=args.total_blocks,
                model=model,
                tokenizer=tokenizer,
            )
        log(
            f"BlockPool: {server.pool.total_blocks} blocks x {server.pool.block_size} tok "
            f"({mib(server.pool.pool_bytes):.1f} MiB)"
        )
        log()

        server.warmup()
        header = (
            f"{'request':<14} {'user':<4} {'prompt_tok':>10} {'out_tok':>7} "
            f"{'submit_s':>8} {'ttft_s':>7} {'tpot_s':>7} {'latency_s':>9}"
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
            "act": 6,
            "name": workload.name,
            "model_id": config.model_id,
            "dtype": config.dtype,
            "device": config.device,
            "seed": args.seed,
            "prefix_mode": mode,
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
                f"{result.submitted_at - run_start:>8.2f} {ttft:>7.3f} "
                f"{_fmt(tpot, 3):>7} {latency:>9.3f}"
            )

        server.run(list(workload.requests), on_result=on_result)
        wall_s = time.perf_counter() - run_start
        emitter.close()

        summary = collector.summary(wall_s)
        stats = server.stats()
        summary["wall_s"] = wall_s
        summary.update(stats)
        summaries[mode] = summary
        outputs_by_mode[mode] = outputs_map

        with (out_dir / "results.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(
                ["request_id", "user_id", "prompt_tokens", "output_tokens", "ttft_s", "latency_s"]
            )
            for r in results:
                writer.writerow(
                    [
                        r.request.request_id,
                        r.request.user_id,
                        r.prompt_tokens,
                        r.output_tokens,
                        round(r.first_token_at - r.submitted_at, 6),
                        round(r.finished_at - r.submitted_at, 6),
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
        log(
            f"Prefilled tokens ................ {stats['prefilled_tokens']} / "
            f"{stats['total_prompt_tokens']} ({stats['prefill_saved_ratio'] * 100:.1f} % saved)"
        )
        log(
            f"Prefix hits / matched blocks .... {stats['hits']} / {stats['matched_blocks']} "
            f"({stats['matched_tokens']} tok)"
        )
        log(
            f"Peak used blocks / evictions .... {stats['peak_used_blocks']} / "
            f"{stats['total_blocks']} blocks | {stats['evictions']} evictions"
        )
        log(f"TTFT mean / p95 (s) ............. {_fmt(summary['mean_ttft_s'], 3)} / {_fmt(summary['p95_ttft_s'], 3)}")
        log(f"Wall time / Output tok/s ........ {wall_s:.2f} s / {_fmt(summary['output_tokens_per_s'], 2)}")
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
        n_s, r_s = summaries["none"], summaries["radix"]
        matched = sum(
            1
            for rid, text in outputs_by_mode["none"].items()
            if outputs_by_mode["radix"].get(rid) == text
        )
        total = len(outputs_by_mode["none"])
        comparison = {
            "seed": args.seed,
            "block_size": args.block_size,
            "total_blocks": args.total_blocks,
            "twins": args.twins,
            "none": n_s,
            "radix": r_s,
            "outputs_matched": matched,
            "outputs_total": total,
        }
        (base / "comparison.json").write_text(
            json.dumps(comparison, indent=2) + "\n", encoding="utf-8"
        )
        print()
        print("Before / after (no prefix cache -> radix prefix cache)")
        print(f"{'metric':<30} {'none':>10} {'radix':>10} {'delta':>10}")
        print("-" * 64)
        for key, label, digits in COMPARISON_KEYS:
            a, b = n_s.get(key), r_s.get(key)
            delta = "n/a" if a is None or b is None else f"{b - a:+.{digits}f}"
            print(f"{label:<30} {_fmt(a, digits):>10} {_fmt(b, digits):>10} {delta:>10}")
        print()
        print(f"Outputs match (radix vs none): {matched}/{total}")
        print(f"Comparison written to {base / 'comparison.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
