import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dashboard.server import (  # noqa: E402
    STATIC_DIR,
    build_replay_payload,
    start_live_server,
    start_replay_server,
)
from engine.events import EventLog  # noqa: E402
from scripts.export_dashboard import render_export_html  # noqa: E402


def _sample_run(tmp_path: Path) -> Path:
    events = [
        {"seq": 1, "t": 0.0, "type": "ARRIVE", "request_id": "req-000-U1", "user_id": "U1",
         "data": {"arrival_s": 0.0, "max_tokens": 2, "prompt_preview": "hi", "prompt_chars": 2}},
        {"seq": 2, "t": 0.05, "type": "ADMIT", "request_id": "req-000-U1", "user_id": "U1",
         "data": {"max_tokens": 2}},
        {"seq": 3, "t": 0.06, "type": "PREFILL", "request_id": "req-000-U1", "user_id": "U1",
         "data": {"prompt_tokens": 4}},
        {"seq": 4, "t": 0.11, "step": 1, "type": "FIRST_TOKEN", "request_id": "req-000-U1",
         "user_id": "U1", "data": {"index": 1, "piece": "Hello"}},
        {"seq": 5, "t": 0.16, "step": 2, "type": "DECODE", "request_id": "req-000-U1",
         "user_id": "U1", "data": {"index": 2, "piece": " world"}},
        {"seq": 6, "t": 0.17, "type": "FINISH", "request_id": "req-000-U1", "user_id": "U1",
         "data": {"finish_reason": "max_tokens", "prompt_tokens": 4, "output_tokens": 2,
                  "ttft_s": 0.06, "tpot_s": 0.05, "latency_s": 0.12,
                  "peak_allocated_mb": 900.0, "peak_reserved_mb": 1000.0, "text": "Hello world"}},
    ]
    ticks = [
        {"seq": 1, "t": 0.11, "step": 1,
         "ran": [{"request_id": "req-000-U1", "user_id": "U1", "phase": "prefill", "tokens": 4}],
         "step_ms": 10.0, "vram": {"allocated": 800, "reserved": 900, "total": 1000}},
        {"seq": 2, "t": 0.16, "step": 2,
         "ran": [{"request_id": "req-000-U1", "user_id": "U1", "phase": "decode", "tokens": 1}],
         "step_ms": 12.0, "vram": {"allocated": 810, "reserved": 900, "total": 1000}},
    ]
    (tmp_path / "events.jsonl").write_text(
        "\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8"
    )
    (tmp_path / "telemetry.jsonl").write_text(
        "\n".join(json.dumps(t) for t in ticks) + "\n", encoding="utf-8"
    )
    summary = {
        "act": 0,
        "name": "synthetic",
        "model_id": "tiny",
        "dtype": "bfloat16",
        "device": "cuda",
        "seed": 0,
        "requests": 1,
        "wall_s": 0.2,
    }
    (tmp_path / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    return tmp_path


def _get_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=5) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _get_text(url: str) -> tuple[int, str, str]:
    with urllib.request.urlopen(url, timeout=5) as resp:
        return resp.status, resp.headers.get("Content-Type", ""), resp.read().decode("utf-8")


def test_build_replay_payload_sorts_and_sets_duration(tmp_path):
    run_dir = _sample_run(tmp_path)
    payload = build_replay_payload(run_dir)
    assert payload["mode"] == "replay"
    assert payload["duration"] == pytest.approx(0.2)
    assert payload["meta"]["act"] == 0
    assert [e["seq"] for e in payload["events"]] == [1, 2, 3, 4, 5, 6]
    assert [tk["step"] for tk in payload["ticks"]] == [1, 2]
    assert payload["summary"]["requests"] == 1


def test_build_replay_payload_reports_missing_files(tmp_path):
    (tmp_path / "summary.json").write_text("{}", encoding="utf-8")
    with pytest.raises(FileNotFoundError) as excinfo:
        build_replay_payload(tmp_path)
    message = str(excinfo.value)
    assert "events.jsonl" in message
    assert "telemetry.jsonl" in message


def test_replay_server_serves_static_and_payload(tmp_path):
    run_dir = _sample_run(tmp_path)
    httpd, url, payload = start_replay_server(run_dir, port=0)
    try:
        status, content_type, html = _get_text(url)
        assert status == 200
        assert "text/html" in content_type
        assert "Serving Inspector" in html
        assert 'src="app.js"' in html
        assert payload["events"]

        status, content_type, js = _get_text(url + "app.js")
        assert status == 200
        assert "javascript" in content_type
        assert "__DASHBOARD_DATA__" in js
        assert (STATIC_DIR / "app.js").read_text(encoding="utf-8") == js

        status, content_type, css = _get_text(url + "styles.css")
        assert status == 200
        assert "text/css" in content_type
        assert ".user-card" in css

        assert _get_json(url + "api/run")["meta"]["name"] == "synthetic"
        with pytest.raises(urllib.error.HTTPError) as excinfo:
            urllib.request.urlopen(url + "api/live", timeout=5)
        assert excinfo.value.code == 404
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_live_server_snapshots_and_static_assets(tmp_path):
    events_path = tmp_path / "events.jsonl"
    telemetry_path = tmp_path / "telemetry.jsonl"
    emitter = EventLog(start_time=0.0, events_path=events_path, telemetry_path=telemetry_path)
    emitter.event("ARRIVE", "req-000-U1", "U1", {"arrival_s": 0.0, "max_tokens": 2}, t=0.0)
    emitter.tick({"step": 1, "ran": [], "step_ms": 5.0}, t=0.01)

    httpd, url = start_live_server(emitter, port=0, meta={"act": 0, "name": "live-test"})
    try:
        first = _get_json(url + "api/live?after_event=0&after_tick=0")
        assert first["mode"] == "live"
        assert first["meta"]["name"] == "live-test"
        assert first["closed"] is False
        assert [e["seq"] for e in first["events"]] == [1]
        assert [tk["seq"] for tk in first["ticks"]] == [1]

        emitter.event("ADMIT", "req-000-U1", "U1", {"max_tokens": 2}, t=0.5)
        emitter.close()
        second = _get_json(url + "api/live?after_event=1&after_tick=1")
        assert [e["type"] for e in second["events"]] == ["ADMIT"]
        assert second["ticks"] == []
        assert second["closed"] is True

        status, content_type, html = _get_text(url)
        assert status == 200
        assert "text/html" in content_type

        with pytest.raises(urllib.error.HTTPError) as excinfo:
            urllib.request.urlopen(url + "nope", timeout=5)
        assert excinfo.value.code == 404
        with pytest.raises(urllib.error.HTTPError) as excinfo:
            urllib.request.urlopen(url + "api/run", timeout=5)
        assert excinfo.value.code == 404
    finally:
        httpd.shutdown()
        httpd.server_close()
        emitter.close()


def test_export_inlines_css_js_and_payload(tmp_path):
    run_dir = _sample_run(tmp_path)
    payload = build_replay_payload(run_dir)
    payload["summary"]["note"] = "contains </script> marker"
    html = render_export_html(payload)

    assert '<link rel="stylesheet" href="styles.css">' not in html
    assert '<script src="app.js"></script>' not in html
    assert "<style>" in html
    assert "window.__DASHBOARD_DATA__" in html
    assert "req-000-U1" in html
    assert "</script> marker" not in html
    assert "<\\/script> marker" in html
    assert ".user-card" in html
    assert "state-badge" in html


def test_build_replay_payload_prefers_meta_json(tmp_path):
    run_dir = _sample_run(tmp_path)
    meta = {
        "act": 4,
        "name": "paged_kv_run",
        "model_id": "Qwen/Qwen2.5-1.5B",
        "dtype": "bfloat16",
        "device": "cuda",
        "seed": 7,
        "kv_mode": "paged",
        "block_size": 16,
        "total_blocks": 128,
    }
    (run_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")

    payload = build_replay_payload(run_dir)
    assert payload["meta"] == meta


def test_build_replay_payload_falls_back_to_summary_json(tmp_path):
    run_dir = _sample_run(tmp_path)
    assert not (run_dir / "meta.json").exists()

    payload = build_replay_payload(run_dir)
    assert payload["meta"] == {
        "act": 0,
        "name": "synthetic",
        "model_id": "tiny",
        "dtype": "bfloat16",
        "device": "cuda",
        "seed": 0,
    }


def test_export_inlines_meta_json_fields(tmp_path):
    run_dir = _sample_run(tmp_path)
    meta = {
        "act": 5,
        "name": "preempt_swap",
        "model_id": "Qwen/Qwen2.5-1.5B",
        "dtype": "bfloat16",
        "device": "cuda",
        "seed": 0,
        "preempt_mode": "swap",
        "block_size": 16,
        "total_blocks": 64,
    }
    (run_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")

    html = render_export_html(build_replay_payload(run_dir))
    assert '"preempt_mode": "swap"' in html
    assert '"total_blocks": 64' in html
    assert '"name": "preempt_swap"' in html


def test_act_scripts_write_meta_json_outside_dashboard_branch():
    import ast

    scripts = [
        "act0_baseline.py",
        "act1_oom.py",
        "act2_batching.py",
        "act3_chunked.py",
        "act4_paged.py",
        "act5_preempt.py",
        "act6_prefix.py",
        "act7_admission.py",
        "finale_unified.py",
    ]
    for name in scripts:
        src = (ROOT / "scripts" / name).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=name)
        in_dashboard_if = set()
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.If)
                and isinstance(node.test, ast.Attribute)
                and node.test.attr == "dashboard"
            ):
                for child in ast.walk(node):
                    in_dashboard_if.add(id(child))

        writes_meta = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant)
            and node.value == "meta.json"
            and id(node) not in in_dashboard_if
        ]
        assert writes_meta, f"{name} must write meta.json outside `if args.dashboard:`"
