"""Per-episode tool gateway: the one implementation of the three LA tools for every access path.

`robot` (forwarded to robot_server), `shell` (jailed, in the episode workspace) and `view_images` (workspace image files),
with the per-attempt tool-call budget counted here once for the whole episode: when it is used up the attempt is
finished automatically and the result is appended to that call's output. The MCP server (scripts/mcp_robot_server.py)
and the Python SDK (client/lffbench_client) are thin clients of this process, so a native harness (Codex, Claude Code)
and any other harness that uses the Python SDK get the same tools, outputs and limits. The gateway runs outside the harness
jail next to robot_server; harness processes only see its HTTP port and token, never robot_server's token, the
workspace files or a shell of their own.

  python scripts/tool_gateway.py --session runs/<...>/session.json
writes <log dir>/gateway.json {url, port, pid, token} (mode 600) once it listens and logs every call to
<log dir>/gateway_transcript.jsonl. HTTP on 127.0.0.1, header "Authorization: Bearer <token>":
  POST /tool            {"name": ..., "arguments": {...}} -> {"content": [...], "is_error", "finished", "calls_in_attempt"}
                        content items: {"type": "text", "text"} / {"type": "image", "mimeType", "data" (base64)}
  GET  /tool_specs?style=raw|mcp|anthropic|openai_responses|openai_chat   the three tool schemas, descriptions verbatim
  GET  /readme          README.md of the episode workspace
  GET  /first_message   preamble + README + first status report, byte-identical to the native harnesses' first
                        message (taken from <log dir>/first_message.txt when the launcher already rendered it)
  GET  /health
  GET  /status          robot_server's `status`, for an SDK harness's own loop (e.g. the reference driver's "Continue ..."
                        nudge, which needs the attempt number): not a tool call, not counted in the per-attempt budget,
                        logged as ev=status; the native harnesses' launcher makes the same call directly
                        (scripts/harness_run.py continue_episode)
Header "X-LFF-Face" labels the access path in the transcript (mcp, sdk, ...). Contract: like mcp_robot_server.py and
api_player.py the gateway is an access path, not part of contract_sha256; the "oracle through every
access path" self-check keeps the paths equal.
"""
import argparse
import base64
import hmac
import json
import os
import secrets
import subprocess
import sys
import threading
import time
import traceback
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from api_player import (SHELL_TOOL, TOOL_LA, VIEW_TOOL_LA, call_server, parse_command, run_shell,  # noqa: E402
                        workspace_image)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS = [TOOL_LA, SHELL_TOOL, VIEW_TOOL_LA]
GATEWAY_FILE = "gateway.json"
TRANSCRIPT = "gateway_transcript.jsonl"


def tool_specs(style="raw"):
    """The three tool schemas in the format a harness registers them in; names, descriptions and parameter schemas
    are the reference driver's, verbatim."""
    if style == "raw":
        return [dict(t) for t in TOOLS]
    if style == "mcp":
        return [dict(name=t["name"], description=t["description"], inputSchema=t["parameters"]) for t in TOOLS]
    if style == "anthropic":
        return [dict(name=t["name"], description=t["description"], input_schema=t["parameters"]) for t in TOOLS]
    if style == "openai_responses":
        return [dict(type="function", name=t["name"], description=t["description"], parameters=t["parameters"])
                for t in TOOLS]
    if style == "openai_chat":
        return [dict(type="function", function=dict(name=t["name"], description=t["description"],
                                                    parameters=t["parameters"])) for t in TOOLS]
    raise ValueError(f"unknown style {style!r}: raw, mcp, anthropic, openai_responses or openai_chat")


class ToolCore:
    """The three tools on one robot_server session, with the per-attempt tool-call budget. Same semantics and output
    text as the reference driver's LA tools."""

    def __init__(self, session_path, carry_from=None):
        """carry_from: a transcript (jsonl with ev=tool, calls_in_attempt, finished) to continue the budget from, for an
        in-process host that is restarted within one episode (mcp_robot_server without a gateway)."""
        sess = json.load(open(session_path))
        self.session_path = os.path.abspath(session_path)
        self.sb, self.port = sess["sandbox"], sess["port"]
        self.log_dir = os.path.dirname(self.session_path)
        iface = json.load(open(os.path.join(self.log_dir, "agent_iface.json")))
        self.token, self.max_tool_calls = iface["token"], int(iface["max_tool_calls"])
        self.calls_in_attempt, self.finished = 0, False
        if carry_from and os.path.exists(carry_from):
            for line in open(carry_from):
                try:
                    d = json.loads(line)
                except ValueError:
                    continue
                if d.get("ev") == "tool" and d.get("calls_in_attempt") is not None:
                    self.calls_in_attempt, self.finished = int(d["calls_in_attempt"]), bool(d.get("finished"))

    def robot(self, cmdline):
        cmd, args = parse_command(cmdline)
        if cmd is None:
            return json.dumps(dict(ok=False, error=args))
        raw = call_server(self.port, self.token, cmd, args)
        try:
            rep = json.loads(raw)
        except ValueError:  # help text
            return raw
        msg = (rep.get("message", "") + " " + rep.get("error", "")) if isinstance(rep, dict) else ""
        if isinstance(rep, dict) and isinstance(rep.get("attempt_ended"), dict):
            msg += " " + rep["attempt_ended"].get("message", "")
        if "episode is over" in msg or "No attempts left" in msg or "Stop now" in msg:
            self.finished = True
        if isinstance(rep, dict) and (rep.get("ended") or isinstance(rep.get("attempt_ended"), dict)):
            self.calls_in_attempt = 0
        return json.dumps(rep)

    def call(self, name, args):
        """-> (content list, is_error); content items as in MCP (text / image with base64 data)."""
        args = args if isinstance(args, dict) else {}
        if not self.finished:
            self.calls_in_attempt += 1
        if name == "robot":
            content, err = [dict(type="text", text=self.robot(str(args.get("command", ""))))], False
        elif name == "shell":
            code, out, dt = run_shell(self.sb, str(args.get("command", "")))
            content, err = [dict(type="text", text=json.dumps(dict(exit_code=code, output=out)))], False
        elif name == "view_images":
            paths = [str(x) for x in (args.get("paths") or [])][:8]
            full = [(x, workspace_image(self.sb, x)) for x in paths]
            ok = [x for x, f in full if f]
            out = dict(ok=bool(ok), attached=ok)
            if len(ok) < len(paths):
                out["not_viewable"] = [x for x, f in full if not f]
            content, err = [dict(type="text", text=json.dumps(out))], False
            for x, f in full:
                if f:
                    mime = "image/png" if f.lower().endswith(".png") else "image/jpeg"
                    content.append(dict(type="image", mimeType=mime, data=base64.b64encode(open(f, "rb").read()).decode()))
        else:
            return [dict(type="text", text=f"unknown tool {name!r}")], True
        if not self.finished and self.calls_in_attempt >= self.max_tool_calls:
            raw = call_server(self.port, self.token, "finish", dict(reason="tool-call budget used up (automatic)"))
            try:
                rep = json.loads(raw)
            except ValueError:
                rep = dict(raw=raw)
            msg = rep.get("message", "") + " " + rep.get("error", "")
            if "episode is over" in msg or "No attempts left" in msg or "Stop now" in msg:
                self.finished = True
            self.calls_in_attempt = 0
            content.append(dict(type="text", text=(f"The budget of {self.max_tool_calls} tool calls for this attempt was "
                                                   f"used up, so the attempt was finished automatically. Result: "
                                                   + json.dumps(rep))))
        return content, err

    def readme(self):
        return open(os.path.join(self.sb, "README.md"), encoding="utf-8").read()

    def first_message(self):
        """The native harnesses' first user message. Rendered by the launcher (harness_run.py) into first_message.txt;
        otherwise rendered here once, with the same single `status` call, and saved there."""
        path = os.path.join(self.log_dir, "first_message.txt")
        if os.path.exists(path):
            return open(path, encoding="utf-8").read()
        sys.path.insert(0, ROOT)
        from lffbench.harnesses.base import first_message_text
        status_json = json.dumps(json.loads(call_server(self.port, self.token, "status", {})))
        text = first_message_text(self.readme(), status_json)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        return text


def log_line(f, d):
    d["t"] = time.time()
    f.write(json.dumps(d, ensure_ascii=False) + "\n")
    f.flush()


def serve(core, port=0, gateway_file=None, watch_parent=True):
    token = secrets.token_hex(16)
    lock = threading.Lock()
    tlog = open(os.path.join(core.log_dir, TRANSCRIPT), "a")
    fm_cache = {}

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype="application/json"):
            data = body if isinstance(body, bytes) else (body if isinstance(body, str) else json.dumps(body)).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype + ("; charset=utf-8" if ctype.startswith("text") or
                                                      ctype == "application/json" else ""))
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _authorized(self):
            got = self.headers.get("Authorization", "")
            return hmac.compare_digest(got.encode(), f"Bearer {token}".encode())

        def do_GET(self):
            u = urllib.parse.urlparse(self.path)
            if u.path == "/health":
                return self._send(200, dict(ok=True))
            if not self._authorized():
                return self._send(401, dict(error="unauthorized"))
            try:
                if u.path == "/tool_specs":
                    style = (urllib.parse.parse_qs(u.query).get("style") or ["raw"])[0]
                    return self._send(200, dict(style=style, tools=tool_specs(style)))
                if u.path == "/readme":
                    return self._send(200, core.readme(), "text/markdown")
                if u.path == "/first_message":
                    with lock:
                        if "text" not in fm_cache:
                            fm_cache["text"] = core.first_message()
                    return self._send(200, fm_cache["text"], "text/plain")
                if u.path == "/status":  # an SDK harness's own status call (not the model's): not counted
                    face = (self.headers.get("X-LFF-Face") or "http")[:32]
                    with lock:
                        raw = call_server(core.port, core.token, "status", {})
                        log_line(tlog, dict(ev="status", face=face))
                    status = json.loads(raw)
                    return self._send(200, {k: status.get(k) for k in ("attempt", "max_attempts", "finished")})
            except ValueError as e:
                return self._send(400, dict(error=str(e)))
            except Exception as e:
                log_line(tlog, dict(ev="error", path=u.path, error=traceback.format_exc()[-2000:]))
                return self._send(500, dict(error=f"{type(e).__name__}: {e}"))
            return self._send(404, dict(error=f"no such path {u.path}"))

        def do_POST(self):
            u = urllib.parse.urlparse(self.path)
            if not self._authorized():
                return self._send(401, dict(error="unauthorized"))
            if u.path != "/tool":
                return self._send(404, dict(error=f"no such path {u.path}"))
            try:
                req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0) or 0)) or b"{}")
                name, args = req.get("name"), req.get("arguments") or {}
            except (ValueError, AttributeError):
                return self._send(400, dict(error="body must be JSON {name, arguments}"))
            face = (self.headers.get("X-LFF-Face") or "http")[:32]
            try:
                with lock:  # one tool call at a time per episode, as in the MCP server and the reference driver
                    t0 = time.time()
                    content, err = core.call(name, args)
                    out = dict(content=content, is_error=err, finished=core.finished,
                               calls_in_attempt=core.calls_in_attempt)
                    log_line(tlog, dict(ev="tool", face=face, name=name, arguments=args, dt=round(time.time() - t0, 2),
                                        is_error=err, output=[c["text"] for c in content if c["type"] == "text"],
                                        images=sum(1 for c in content if c["type"] == "image"),
                                        finished=core.finished, calls_in_attempt=core.calls_in_attempt))
            except Exception as e:
                log_line(tlog, dict(ev="error", face=face, name=name, error=traceback.format_exc()[-2000:]))
                return self._send(500, dict(error=f"{type(e).__name__}: {e}"))
            return self._send(200, out)

    srv = ThreadingHTTPServer(("127.0.0.1", port), H)
    srv.daemon_threads = True
    port = srv.server_address[1]
    info = dict(url=f"http://127.0.0.1:{port}", port=port, pid=os.getpid(), token=token)
    gateway_file = gateway_file or os.path.join(core.log_dir, GATEWAY_FILE)
    tmp = gateway_file + ".tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(info, f)
    os.replace(tmp, gateway_file)
    log_line(tlog, dict(ev="start", pid=os.getpid(), port=port, session=core.session_path,
                        max_tool_calls=core.max_tool_calls))
    import signal
    signal.signal(signal.SIGTERM, lambda *_: threading.Thread(target=srv.shutdown, daemon=True).start())
    if watch_parent:  # exit with the launcher, also when it is killed without cleaning up
        ppid = os.getppid()

        def watch():
            while os.getppid() == ppid:
                time.sleep(2)
            srv.shutdown()
        threading.Thread(target=watch, daemon=True).start()
    try:
        srv.serve_forever(poll_interval=0.5)
    finally:
        log_line(tlog, dict(ev="stop"))
        srv.server_close()


# ------------------------------------------------------------------------------------------------ launcher helpers
def start_gateway(session_path, python=None, timeout_s=30, env=None):
    """Start a gateway for one episode (child of the caller) and wait until it listens. -> (Popen, info dict with url,
    port, pid, token). The caller stops it with stop_gateway()."""
    log_dir = os.path.dirname(os.path.abspath(session_path))
    gfile = os.path.join(log_dir, GATEWAY_FILE)
    if os.path.exists(gfile):
        os.remove(gfile)
    err = open(os.path.join(log_dir, "gateway_stderr.txt"), "ab")
    p = subprocess.Popen([python or sys.executable, os.path.abspath(__file__), "--session", os.path.abspath(session_path)],
                         stdin=subprocess.DEVNULL, stdout=err, stderr=err, env=env)
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if p.poll() is not None:
            raise RuntimeError(f"tool gateway exited with code {p.returncode}; see {log_dir}/gateway_stderr.txt")
        if os.path.exists(gfile):
            return p, json.load(open(gfile))
        time.sleep(0.05)
    stop_gateway(p)
    raise RuntimeError(f"tool gateway did not start within {timeout_s} s")


def stop_gateway(p):
    if p is None or p.poll() is not None:
        return
    p.terminate()
    try:
        p.wait(timeout=10)
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", required=True, help="session.json written by start_robot_session.sh (la style)")
    ap.add_argument("--port", type=int, default=0, help="0 = pick a free port")
    ap.add_argument("--gateway-file", default=None, help=f"default <log dir>/{GATEWAY_FILE}")
    ap.add_argument("--no-watch-parent", action="store_true", help="keep running when the launcher exits")
    a = ap.parse_args()
    serve(ToolCore(a.session), port=a.port, gateway_file=a.gateway_file, watch_parent=not a.no_watch_parent)


if __name__ == "__main__":
    main()
