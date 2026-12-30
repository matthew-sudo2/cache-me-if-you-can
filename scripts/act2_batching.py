import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch

from engine.batching_server import BatchingServer
from engine.config import EngineConfig
from engine.events import EventLog
from engine.kv import mib
from engine.metrics import MetricsCollector
from engine.request import RequestResult
from sim.workload import ACT2_BURST_COUNT, build_act2_workload

POLICY_DESCRIPTIONS = {
    "static": (
        "Static batching (before): collect up to batch_size requests (closing when full or "
        "window_s after the first arrival), prefill each, then decode the batch in lockstep "
        "until its slowest member finishes. Finished rows idle in their slots; arrivals wait "
        "for the next batch."
    ),
    "continuous": (
        "Continuous batching (after): admit each arrival when due, decode all active requests "
        "in one batched forward per tick, add a new row right after its prefill and drop "
        "finished rows immediately. No idle gap between batches."
    ),
}

COMPARISON_KEYS = [
    ("wall_s", "Wall time (s)", 2),
    ("output_tokens_per_s", "Output tok/s", 2),
    ("prefill_steps", "Prefill steps", 0),
    ("decode_steps", "Decode steps", 0),
    ("total_steps", "Total GPU steps", 0),
    ("mean_decode_batch", "Mean decode batch (req/tick)", 2),
    ("max_batch", "Peak batch slots", 0),
    ("slot_steps", "Decode slot-steps", 0),
    ("idle_slot_steps", "Idle slot-steps", 0),
    ("slot_utilization", "Slot utilization", 3),
    ("mean_ttft_s", "TTFT mean (s)", 3),
    ("p95_ttft_s", "TTFT p95 (s)", 3),
    ("mean_tpot_s", "TPOT mean (s)", 4),
    ("mean_latency_s", "Latency mean (s)", 3),
    ("p50_latency_s", "Latency p50 (s)", 3),
    ("p95_latency_s", "Latency p95 (s)", 3),
    ("mean_queue_wait_s", "Queue wait mean (s)", 3),
    ("max_queue_wait_s", "Queue wait max (s)", 3),
    ("peak_allocated_mb", "Peak VRAM allocated (MiB)", 1),
    ("peak_reserved_mb", "Peak VRAM reserved (MiB)", 1),
]


def _fmt(value: float | None, digits: int = 2) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _compare_act0(act0_path: Path) -> dict:
    if not act0_path.exists():
        return {"compared": 0, "matched": 0, "mismatches": [], "note": "Act 0 outputs not found"}
    act0 = {}
    for line in act0_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            act0[record["request_id"]] = record["text"]
    return {"act0": act0}


def main() -> int:
    parser = argparse.ArgumentParser(description="Act 2 - continuous batching")
    parser.add_argument("--model-id", default=EngineConfig.model_id)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--policy",
        choices=["static", "continuous", "both"],
        default="both",
        help="Scheduling policy to run; 'both' runs static then continuous and compares.",
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--window-s", type=float, default=0.4)
    parser.add_argument("--burst", type=int, default=ACT2_BURST_COUNT)
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help=(
            "Output directory. Default runs/act2/<policy>; with --policy both, "
            "each policy goes to <out>/<policy>; with a single policy, files go to <out>."
        ),
    )
    parser.add_argument(
        "--dashboard",
        action="store_true",
        help="Serve the live dashboard for a single-policy run and stay open until Ctrl+C.",
    )
    parser.add_argument("--dashboard-port", type=int, default=8765)
    parser.add_argument(
        "--no-open", action="store_true", help="Do not open the browser automatically."
    )
    args = parser.parse_args()

    policies = ["static", "continuous"] if args.policy == "both" else [args.policy]
    if args.dashboard and len(policies) > 1:
        print("--dashboard requires a single --policy (static or continuous).")
        return 1
    base = args.out if args.out is not None else ROOT / "runs" / "act2"
    if args.policy == "both":
        out_dirs = {policy: base / policy for policy in policies}
    elif args.out is not None:
        out_dirs = {args.policy: base}
    else:
        out_dirs = {args.policy: base / args.policy}
    for out_dir in out_dirs.values():
        out_dir.mkdir(parents=True, exist_ok=True)

    config = EngineConfig(model_id=args.model_id, seed=args.seed)
    workload = build_act2_workload(seed=args.seed, burst=args.burst)
    burst_requests = [r for r in workload.requests if r.user_id == "U7"]
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    model = None
    tokenizer = None
    summaries: dict[str, dict] = {}

    for policy in policies:
        out_dir = out_dirs[policy]
        log_lines: list[str] = []

        def log(message: str = "") -> None:
            print(message, flush=True)
            log_lines.append(message)

        log(
            f"Act 2 - Continuous batching | policy={policy} | model={config.model_id} | "
            f"dtype={config.dtype} | device={config.device}"
        )
        log(POLICY_DESCRIPTIONS[policy])
        log()
        load_start = time.perf_counter()
        if model is None:
            log("Loading model ...")
            server = BatchingServer(
                config, policy=policy, batch_size=args.batch_size, window_s=args.window_s
            )
            model, tokenizer = server.model, server.tokenizer
            log(f"Model loaded in {time.perf_counter() - load_start:.2f}s")
            model_cfg = server.model.config
            head_dim = getattr(
                model_cfg, "head_dim", model_cfg.hidden_size // model_cfg.num_attention_heads
            )
            log(
                "KV cache formula: 2 (K,V) x "
                f"{model_cfg.num_hidden_layers} layers x "
                f"{model_cfg.num_key_value_heads} KV heads x {head_dim} head_dim x 2 B = "
                f"{server.kv_bytes_per_token / 1024:.1f} KiB/token"
            )
            log(f"Weights allocated after load: {mib(server.weights_bytes):.1f} MiB")
        else:
            log("Using the already-loaded model.")
            server = BatchingServer(
                config,
                policy=policy,
                batch_size=args.batch_size,
                window_s=args.window_s,
                model=model,
                tokenizer=tokenizer,
            )
        log(
            f"Scheduler: policy={policy} | batch_size={args.batch_size} | "
            f"window_s={args.window_s}"
        )
        log()

        log("Warmup (excluded from metrics) ...")
        warmup_start = time.perf_counter()
        server.warmup()
        log(f"Warmup done in {time.perf_counter() - warmup_start:.2f}s")
        log()

        log(
            f"Workload: {workload.name} | seed={workload.seed} | "
            f"requests={len(workload.requests)} "
            f"(U1-U5 baseline + {len(burst_requests)} U7 burst at "
            f"t={burst_requests[0].arrival_s:.2f} s)"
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
            "act": 2,
            "name": workload.name,
            "model_id": config.model_id,
            "dtype": config.dtype,
            "device": config.device,
            "seed": args.seed,
            "policy": policy,
            "batch_size": args.batch_size,
            "window_s": args.window_s,
            "burst": args.burst,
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

                server.run(workload.requests, on_result=on_result)
        finally:
            emitter.close()
        run_wall_s = time.perf_counter() - run_start

        if torch.cuda.is_available():
            peak_allocated_mb = torch.cuda.max_memory_allocated() / 2**20
            peak_reserved_mb = torch.cuda.max_memory_reserved() / 2**20
        else:
            peak_allocated_mb = peak_reserved_mb = 0.0
        stats = server.scheduler_stats()
        finished_ids = set(completed_ids)
        missing = [r.request_id for r in workload.requests if r.request_id not in finished_ids]

        ref = _compare_act0(ROOT / "runs" / "act0" / "outputs.jsonl")
        own_outputs = {}
        for line in (out_dir / "outputs.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                record = json.loads(line)
                own_outputs[record["request_id"]] = record["text"]
        if "act0" in ref:
            compared = sorted(set(own_outputs) & set(ref["act0"]))
            mismatches = [rid for rid in compared if own_outputs[rid] != ref["act0"][rid]]
            act0_check = {
                "compared": len(compared),
                "matched": len(compared) - len(mismatches),
                "mismatches": mismatches,
                "note": "",
            }
        else:
            act0_check = {
                "compared": 0,
                "matched": 0,
                "mismatches": [],
                "note": ref.get("note", ""),
            }

        summary = {
            "act": 2,
            "name": workload.name,
            "model_id": config.model_id,
            "dtype": config.dtype,
            "device": config.device,
            "seed": args.seed,
            "policy": policy,
            "batch_size": args.batch_size,
            "window_s": args.window_s,
            "burst": args.burst,
            "kv_bytes_per_token": server.kv_bytes_per_token,
            "weights_mb": round(mib(server.weights_bytes), 1),
            "requests_arrived": len(workload.requests),
            "requests_completed": len(collector.records),
            "requests_missing": missing,
            "outcome": "completed" if not missing else "incomplete",
            **collector.summary(wall_s=run_wall_s),
            "peak_allocated_mb": round(peak_allocated_mb, 1),
            "peak_reserved_mb": round(peak_reserved_mb, 1),
            **stats,
            "act0_outputs": act0_check,
        }
        collector.write_run(out_dir, summary)
        summaries[policy] = summary

        log()
        if stats["batches"]:
            log("Static batches")
            batch_header = (
                f"{'batch':>5} {'slots':>5} {'open_s':>7} {'close_s':>7} "
                f"{'decode_steps':>12} {'slot_steps':>10} {'active_steps':>12} "
                f"{'idle_steps':>10} requests"
            )
            log(batch_header)
            log("-" * len(batch_header))
            for batch in stats["batches"]:
                idle = batch["slot_steps"] - batch["active_slot_steps"]
                log(
                    f"{batch['batch']:>5} {batch['slots']:>5} {batch['open_s']:>7.2f} "
                    f"{batch['close_s']:>7.2f} {batch['decode_steps']:>12} "
                    f"{batch['slot_steps']:>10} {batch['active_slot_steps']:>12} "
                    f"{idle:>10} {', '.join(batch['requests'])}"
                )
            log()

        log("Summary (all completed requests)")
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
        log("Scheduler")
        log("-" * len(header))
        log(f"Prefill steps ................... {stats['prefill_steps']}")
        log(f"Decode steps .................... {stats['decode_steps']}")
        log(f"Total GPU steps ................. {stats['total_steps']}")
        log(
            "Mean decode batch ............... "
            f"{_fmt(stats['mean_decode_batch'], 2)} requests / decode step"
        )
        log(f"Peak batch ...................... {stats['max_batch']} slots")
        log(
            "Slot utilization ................ "
            f"{_fmt((stats['slot_utilization'] or 0.0) * 100, 1)} % "
            f"({stats['decode_tokens']} active / {stats['slot_steps']} slot-steps)"
        )
        log(
            f"Idle slot-steps ................. {stats['idle_slot_steps']} "
            f"over {stats['decode_steps']} decode steps"
        )
        log()
        if act0_check["compared"]:
            log(
                f"Outputs vs Act 0 ............... {act0_check['matched']}/"
                f"{act0_check['compared']} baseline requests identical (greedy)"
            )
        else:
            log(f"Outputs vs Act 0 ............... skipped ({act0_check['note']})")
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

    if len(summaries) == 2:
        comparison = {
            "act": 2,
            "name": workload.name,
            "seed": args.seed,
            "batch_size": args.batch_size,
            "window_s": args.window_s,
            "burst": args.burst,
            "static": {key: summaries["static"].get(key) for key, _, _ in COMPARISON_KEYS},
            "continuous": {
                key: summaries["continuous"].get(key) for key, _, _ in COMPARISON_KEYS
            },
        }
        comparison_path = base / "comparison.json"
        comparison_path.write_text(json.dumps(comparison, indent=2) + "\n", encoding="utf-8")
        print()
        print("Before / after (static batching -> continuous batching)")
        print(f"{'metric':<32} {'static':>10} {'continuous':>11} {'delta':>10}")
        print("-" * 66)
        for key, label, digits in COMPARISON_KEYS:
            av = summaries["static"].get(key)
            bv = summaries["continuous"].get(key)
            if av is None or bv is None:
                continue
            print(f"{label:<32} {av:>10.{digits}f} {bv:>11.{digits}f} {bv - av:>+10.{digits}f}")
        print()
        print(f"Comparison written to {comparison_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
