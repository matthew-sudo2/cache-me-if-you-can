import json
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

STATIC_DIR = Path(__file__).resolve().parents[2] / "dashboard"
ASSETS_DIR = Path(__file__).resolve().parents[2] / "assets"
CHARACTERS_DIR = ASSETS_DIR / "characters"
CHARACTER_NAMES = (
    "queued", "prefill", "decode", "swapped",
    "finished", "cancelled", "rejected", "failed",
)

STATIC_FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/styles.css": ("styles.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "application/javascript; charset=utf-8"),
    "/logo.png": (ASSETS_DIR / "logo.png", "image/png"),
    **{
        f"/characters/{name}.png": (CHARACTERS_DIR / f"{name}.png", "image/png")
        for name in CHARACTER_NAMES
    },
}


def load_jsonl(path: str | Path) -> list[dict]:
    records: list[dict] = []
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def build_replay_payload(run_dir: str | Path) -> dict:
    run_dir = Path(run_dir)
    events_path = run_dir / "events.jsonl"
    telemetry_path = run_dir / "telemetry.jsonl"
    summary_path = run_dir / "summary.json"
    missing = [
        p.name for p in (events_path, telemetry_path, summary_path) if not p.exists()
    ]
    if missing:
        raise FileNotFoundError(
            f"{run_dir} is missing {', '.join(missing)}; rerun the act script to "
            "generate events and telemetry."
        )
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    meta_path = run_dir / "meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    else:
        meta = {
            "act": summary.get("act"),
            "name": summary.get("name"),
            "model_id": summary.get("model_id"),
            "dtype": summary.get("dtype"),
            "device": summary.get("device"),
            "seed": summary.get("seed"),
        }
    events = load_jsonl(events_path)
    ticks = load_jsonl(telemetry_path)
    events.sort(key=lambda r: (r["t"], r.get("seq", 0)))
    ticks.sort(key=lambda r: (r["t"], r.get("seq", 0)))
    end_times = [float(summary.get("wall_s", 0.0))]
    end_times += [float(r["t"]) for r in events]
    end_times += [float(tk["t"]) for tk in ticks]
    duration = max(end_times) or 1.0
    return {
        "mode": "replay",
        "meta": meta,
        "summary": summary,
        "events": events,
        "ticks": ticks,
        "duration": duration,
    }


class DashboardHandler(BaseHTTPRequestHandler):
    server_version = "ServingInspector/0.1"

    def log_message(self, fmt, *args):
        return

    def _send(self, status: int, body, content_type: str) -> None:
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode("utf-8")
        elif isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path
        query = parse_qs(parsed.query)
        try:
            if path == "/api/live":
                self._handle_live(query)
            elif path == "/api/run":
                self._handle_run()
            elif path in STATIC_FILES:
                self._handle_static(*STATIC_FILES[path])
            else:
                self._send(404, {"error": "not found", "path": path}, "application/json")
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as exc:
            self._send(500, {"error": str(exc)}, "application/json")

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/reset":
            cb = self.server.on_reset
            if cb is None:
                self._send(404, {"error": "live reset not enabled"}, "application/json")
                return
            try:
                self._send(200, cb(), "application/json")
            except Exception as exc:
                self._send(500, {"error": str(exc)}, "application/json")
            return
        if parsed.path != "/api/inject":
            self._send(404, {"error": "not found", "path": parsed.path}, "application/json")
            return
        cb = self.server.on_inject
        if cb is None:
            self._send(404, {"error": "live injection not enabled"}, "application/json")
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            body = json.loads(raw.decode("utf-8"))
            result = cb(body)
            self._send(200, result, "application/json")
        except Exception as exc:
            self._send(400, {"error": str(exc)}, "application/json")

    def _handle_static(self, name: str | Path, content_type: str) -> None:
        path = name if isinstance(name, Path) else self.server.static_dir / name
        self._send(200, path.read_bytes(), content_type)

    def _handle_live(self, query: dict) -> None:
        emitter = self.server.emitter
        if emitter is None:
            self._send(
                404,
                {"error": "live mode not available; use replay"},
                "application/json",
            )
            return
        after_event = int(query.get("after_event", ["0"])[0])
        after_tick = int(query.get("after_tick", ["0"])[0])
        snap = emitter.snapshot(after_event=after_event, after_tick=after_tick)
        snap["mode"] = "live"
        snap["meta"] = self.server.meta
        snap["inject_enabled"] = self.server.on_inject is not None
        snap["reset_gen"] = self.server.reset_gen
        self._send(200, snap, "application/json")

    def _handle_run(self) -> None:
        payload = self.server.replay_payload
        if payload is None:
            self._send(404, {"error": "replay mode not available"}, "application/json")
            return
        self._send(200, payload, "application/json")


def _make_server(host: str, port: int, static_dir: str | Path) -> ThreadingHTTPServer:
    if not (Path(static_dir) / "index.html").exists():
        raise FileNotFoundError(f"Dashboard front-end not found in {static_dir}")
    httpd = ThreadingHTTPServer((host, port), DashboardHandler)
    httpd.daemon_threads = True
    httpd.static_dir = Path(static_dir)
    httpd.emitter = None
    httpd.meta = {}
    httpd.replay_payload = None
    httpd.on_inject = None
    httpd.on_reset = None
    httpd.reset_gen = 0
    return httpd


def _serve_in_thread(httpd: ThreadingHTTPServer, url: str, open_browser: bool):
    thread = threading.Thread(
        target=httpd.serve_forever, kwargs={"poll_interval": 0.2}, daemon=True
    )
    thread.start()
    if open_browser:
        timer = threading.Timer(0.35, lambda: webbrowser.open(url))
        timer.daemon = True
        timer.start()
    return thread


def start_live_server(
    emitter,
    port: int = 8765,
    meta: dict | None = None,
    open_browser: bool = False,
    host: str = "127.0.0.1",
    static_dir: str | Path | None = None,
    on_inject=None,
    on_reset=None,
):
    httpd = _make_server(host, port, static_dir or STATIC_DIR)
    httpd.emitter = emitter
    httpd.meta = meta or {}
    httpd.on_inject = on_inject
    httpd.on_reset = on_reset
    url = f"http://{host}:{httpd.server_address[1]}/"
    _serve_in_thread(httpd, url, open_browser)
    return httpd, url


def start_replay_server(
    run_dir: str | Path,
    port: int = 8765,
    open_browser: bool = False,
    host: str = "127.0.0.1",
    static_dir: str | Path | None = None,
):
    payload = build_replay_payload(run_dir)
    httpd = _make_server(host, port, static_dir or STATIC_DIR)
    httpd.replay_payload = payload
    httpd.meta = payload["meta"]
    url = f"http://{host}:{httpd.server_address[1]}/"
    _serve_in_thread(httpd, url, open_browser)
    return httpd, url, payload
