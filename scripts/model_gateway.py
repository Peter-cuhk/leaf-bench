"""Per-run model-API gateway: the native harness's only road to its model API.

The harness (Codex, Claude Code, or another harness built on a model API) is pointed at this process instead of its model
API; the gateway forwards model requests unchanged to the same upstream with the harness's own credentials (it never
stores or logs a key or a header) and refuses, without forwarding, everything that would let the model use something
outside the benchmark's three tools:
  - a path that is not a model call (connectors, apps, plugins, files, conversations, web search endpoints, ...);
  - a request declaring a tool the harness does not run itself: any OpenAI tool type other than function / custom /
    namespace (web_search, file_search, code_interpreter, image_generation, remote mcp, computer_use, local_shell ...),
    any Anthropic tool with a server/built-in type (web_search_*, web_fetch_*, code_execution_*, bash_*, ...);
  - a provider-side field (stored prompt, remote MCP servers, search options, containers);
  - an image or file given as an http(s) address for the provider to fetch (data: URLs are fine);
  - a body the gateway cannot read (more than one Content-Encoding, an encoding it cannot decode, not one JSON object).
A refusal is answered 403 with an error naming the reason and is recorded; it does not void the trial (nothing tells
the agent trying is forbidden), the launcher flags it in harness.json for a look. The motivating case: a harness offered tools that ran on the
provider's servers, outside the container's network rules, and agents used them.

It also counts tokens per request from the response (OpenAI `response.completed` usage, Anthropic message_start /
message_delta usage, or a JSON body's usage), records every model name a request names (to check that every call of
the run uses the model under test), and can stop the run at a token budget (`budget_stop`).

  python scripts/model_gateway.py --upstream https://api.openai.com/v1 --kind openai --log-dir <run log dir>
writes <log dir>/model_gateway.json {url, port, pid, upstream_host} once it listens, one line per request to
<log dir>/model_gateway_usage.jsonl (method, path, status, refusal reason, tool types, model, tokens; never a body or
a header) and the running totals to <log dir>/model_gateway_totals.json. Listens on 127.0.0.1 only. Not part of
contract_sha256 (an access path, like tool_gateway.py).
"""
import argparse
import gzip
import http.client
import json
import os
import re
import shutil
import ssl
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
import uuid
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

GATEWAY_FILE = "model_gateway.json"
USAGE_LOG = "model_gateway_usage.jsonl"
TOTALS = "model_gateway_totals.json"
MAX_BODY = 256 * 1024 * 1024
READ_TIMEOUT_S = 1800

# model calls, as paths relative to the upstream base URL (query strings ignored)
ALLOWED_PATHS = {
    "openai": [("POST", r"responses"), ("POST", r"responses/compact"), ("POST", r"responses/input_tokens"),
               ("GET", r"models(/[^/]+)?")],
    "anthropic": [("POST", r"v1/messages"), ("POST", r"v1/messages/count_tokens"), ("GET", r"v1/models(/[^/]+)?")],
}
# the provider's Files API, for a harness that uploads request images (--allow-files; off by default): same provider,
# same key, no other use than the next request
FILE_PATHS = [("POST", r"v1/files"), ("GET", r"v1/files(/[^/]+)?"), ("DELETE", r"v1/files/[^/]+")]
# what a harness sends by itself at start-up without being a model call: refused, counted apart, not a refusal
HARNESS_PROBES = {"anthropic": [("HEAD", r"api/hello"), ("GET", r"api/hello")]}
OPENAI_CLIENT_TOOL_TYPES = {None, "function", "custom", "namespace"}
PROVIDER_SIDE_FIELDS = {
    "openai": {"prompt", "mcp_servers", "web_search_options", "container", "plugins", "search_parameters",
               "enable_search", "tool_resources"},
    "anthropic": {"mcp_servers", "container"},
}
HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailer", "transfer-encoding",
       "upgrade", "host", "content-length", "accept-encoding"}


# ------------------------------------------------------------------------------------------------------- checks
def decode_body(raw, encoding):
    """-> (decoded bytes or None, note). One Content-Encoding at most."""
    enc = [e.strip().lower() for e in (encoding or "").split(",") if e.strip() and e.strip().lower() != "identity"]
    if not enc:
        return raw, None
    if len(enc) > 1:
        return None, "several content encodings"
    e = enc[0]
    try:
        if e == "gzip":
            return gzip.decompress(raw), None
        if e == "deflate":
            return zlib.decompress(raw), None
        if e == "zstd":
            try:
                import zstandard
                return zstandard.ZstdDecompressor().decompressobj().decompress(raw), None
            except ImportError:
                if shutil.which("zstd"):
                    p = subprocess.run(["zstd", "-d", "-c"], input=raw, capture_output=True, timeout=60)
                    if p.returncode == 0:
                        return p.stdout, None
                return None, "zstd body and neither the zstandard module nor the zstd program"
    except Exception as ex:
        return None, f"{e}: {type(ex).__name__}"
    return None, f"unsupported content encoding {e}"


def _tool_types_openai(tools, out):
    for t in tools or []:
        if not isinstance(t, dict):
            out.append(("<not an object>", False))
            continue
        ty = t.get("type")
        out.append((ty, ty in OPENAI_CLIENT_TOOL_TYPES))
        if ty == "namespace":
            _tool_types_openai(t.get("tools"), out)


def declared_tools(kind, body):
    """-> [(type, allowed)] for every tool the request declares (top-level, inside input items, inside namespaces)."""
    out = []
    if kind == "openai":
        _tool_types_openai(body.get("tools"), out)
        for it in body.get("input") or []:
            if isinstance(it, dict) and "tools" in it:
                _tool_types_openai(it.get("tools"), out)
    else:
        for t in body.get("tools") or []:
            ty = t.get("type") if isinstance(t, dict) else "<not an object>"
            out.append((ty, ty in (None, "custom")))
    return out


def remote_fetches(obj):
    """Structured fields that ask the provider to fetch an http(s) address (images, files, documents)."""
    hits = []

    def walk(o):
        if isinstance(o, dict):
            for k in ("image_url", "file_url", "url"):
                v = o.get(k)
                if isinstance(v, dict):
                    v = v.get("url")
                if isinstance(v, str) and re.match(r"https?://", v, re.I) and (
                        k != "url" or o.get("type") in ("url", "image_url", "input_image", "input_file")):
                    hits.append(k)
            src = o.get("source")
            if isinstance(src, dict) and src.get("type") == "url":
                hits.append("source.url")
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    walk(obj.get("input") if "input" in obj else obj.get("messages"))
    return hits


def check_request(kind, method, rel, headers, raw, allow_files=False):
    """-> (refusal reason or None, info dict). info: tool types, model, probe flag."""
    info = {}
    path = rel.split("?", 1)[0].strip("/")
    if allow_files and any(method == m and re.fullmatch(pat, path) for m, pat in FILE_PATHS):
        info["files"] = True
        return None, info
    for m, pat in HARNESS_PROBES.get(kind, []):
        if method == m and re.fullmatch(pat, path):
            return "harness_probe", info
    if not any(method == m and re.fullmatch(pat, path) for m, pat in ALLOWED_PATHS[kind]):
        return "path_not_allowed", info
    if method != "POST":
        return None, info
    body, note = decode_body(raw, headers.get("Content-Encoding"))
    if body is None:
        info["note"] = note
        return "body_unreadable", info
    try:
        obj = json.loads(body)
    except ValueError:
        return "body_unreadable", info
    if not isinstance(obj, dict):
        return "body_unreadable", info
    info["model"] = obj.get("model")
    tools = declared_tools(kind, obj)
    info["tool_types"] = sorted({str(t) for t, _ in tools})
    info["n_tools"] = len(tools)
    bad = sorted({str(t) for t, ok in tools if not ok})
    if bad:
        info["refused_tool_types"] = bad
        return "server_tool", info
    side = sorted(PROVIDER_SIDE_FIELDS[kind] & set(obj))
    if side:
        info["provider_side_fields"] = side
        return "provider_side_field", info
    rf = remote_fetches(obj)
    if rf:
        info["remote_fetch"] = sorted(set(rf))
        return "remote_fetch", info
    return None, info


# ------------------------------------------------------------------------------------------------------- usage
def _norm_usage(kind, u):
    if not isinstance(u, dict):
        return {}
    if kind == "openai":
        return dict(input=u.get("input_tokens"), cached_input=(u.get("input_tokens_details") or {}).get("cached_tokens"),
                    output=u.get("output_tokens"),
                    reasoning=(u.get("output_tokens_details") or {}).get("reasoning_tokens"))
    return dict(input=u.get("input_tokens"), cached_input=u.get("cache_read_input_tokens"),
                cache_write=u.get("cache_creation_input_tokens"), output=u.get("output_tokens"))


class UsageTap:
    """Reads the response as it streams by (SSE lines or one JSON body) and keeps the last usage it reports."""

    def __init__(self, kind, ctype):
        self.kind, self.sse = kind, "event-stream" in (ctype or "")
        self.buf, self.usage = b"", {}

    def feed(self, chunk):
        self.buf += chunk
        if not self.sse:
            if len(self.buf) > 64 * 1024 * 1024:
                self.buf = b""
            return
        *lines, self.buf = self.buf.split(b"\n")
        for ln in lines:
            if ln.startswith(b"data:") and b"usage" in ln:
                try:
                    ev = json.loads(ln[5:].strip())
                except ValueError:
                    continue
                self._event(ev)

    def _event(self, ev):
        if not isinstance(ev, dict):
            return
        if self.kind == "openai" and ev.get("type") in ("response.completed", "response.incomplete", "response.failed"):
            self.usage = _norm_usage("openai", (ev.get("response") or {}).get("usage"))
        elif self.kind == "anthropic":
            if ev.get("type") == "message_start":
                self.usage = _norm_usage("anthropic", (ev.get("message") or {}).get("usage"))
            elif ev.get("type") == "message_delta" and isinstance(ev.get("usage"), dict):
                u = _norm_usage("anthropic", ev["usage"])
                self.usage.update({k: v for k, v in u.items() if v is not None})

    def close(self):
        if not self.sse and self.buf:
            try:
                obj = json.loads(self.buf)
                if isinstance(obj, dict) and "usage" in obj:
                    self.usage = _norm_usage(self.kind, obj["usage"])
            except ValueError:
                pass
        return self.usage


# ------------------------------------------------------------------------------------------------------- forwarding
SYSTEM_CA_FILES = ("/etc/ssl/certs/ca-certificates.crt", "/etc/pki/tls/certs/ca-bundle.crt", "/etc/ssl/cert.pem")


def ca_file():
    """SSL_CERT_FILE, else certifi's bundle, else the system bundle: the venv's Python may ship without a CA store
    (README: "certificate errors from the API")."""
    if os.environ.get("SSL_CERT_FILE"):
        return os.environ["SSL_CERT_FILE"]
    try:
        import certifi
        return certifi.where()
    except ImportError:
        return next((p for p in SYSTEM_CA_FILES if os.path.exists(p)), None)


def upstream_connection(u):
    """HTTP(S) connection to the upstream host, through HTTPS_PROXY / HTTP_PROXY unless NO_PROXY exempts it."""
    host, port = u.hostname, u.port or (443 if u.scheme == "https" else 80)
    proxy = None if urllib.request.proxy_bypass(host) else urllib.request.getproxies().get(u.scheme)
    if u.scheme == "https":
        ctx = ssl.create_default_context(cafile=ca_file())
        if proxy:
            p = urllib.parse.urlsplit(proxy)
            c = http.client.HTTPSConnection(p.hostname, p.port or 80, context=ctx, timeout=READ_TIMEOUT_S)
            c.set_tunnel(host, port)
            return c, False
        return http.client.HTTPSConnection(host, port, context=ctx, timeout=READ_TIMEOUT_S), False
    if proxy:
        p = urllib.parse.urlsplit(proxy)
        return http.client.HTTPConnection(p.hostname, p.port or 80, timeout=READ_TIMEOUT_S), True
    return http.client.HTTPConnection(host, port, timeout=READ_TIMEOUT_S), False


class Totals:
    KEYS = ("requests", "forwarded", "harness_probes", "refused_paths", "refused_server_tools", "refused_fields",
            "refused_remote_fetch", "refused_bodies", "refused_budget", "upstream_errors")

    def __init__(self, path, budget_in=None, budget_out=None):
        self.path, self.lock = path, threading.Lock()
        self.d = {k: 0 for k in self.KEYS}
        self.d.update(tokens=dict(input=0, cached_input=0, output=0, reasoning=0), models={}, refused_examples=[],
                      budget_in=budget_in, budget_out=budget_out, budget_stop=None)

    def over_budget(self):
        t = self.d["tokens"]
        if self.d["budget_in"] is not None and t["input"] >= self.d["budget_in"]:
            return "input"
        if self.d["budget_out"] is not None and t["output"] >= self.d["budget_out"]:
            return "output"
        return None

    def add(self, rec):
        with self.lock:
            d = self.d
            d["requests"] += 1
            r = rec.get("refused")
            key = dict(harness_probe="harness_probes", path_not_allowed="refused_paths", server_tool="refused_server_tools",
                       provider_side_field="refused_fields", remote_fetch="refused_remote_fetch",
                       body_unreadable="refused_bodies", budget_stop="refused_budget").get(r)
            if key:
                d[key] += 1
                if r != "harness_probe" and len(d["refused_examples"]) < 20:
                    d["refused_examples"].append({k: rec.get(k) for k in ("method", "path", "refused", "refused_tool_types",
                                                                         "provider_side_fields", "note")})
            elif rec.get("status") is None:
                d["upstream_errors"] += 1
            else:
                d["forwarded"] += 1
            if rec.get("model"):
                d["models"][rec["model"]] = d["models"].get(rec["model"], 0) + 1
            for k, v in (rec.get("usage") or {}).items():
                if isinstance(v, int) and k in d["tokens"]:
                    d["tokens"][k] += v
            if d["budget_stop"] is None and self.over_budget():
                d["budget_stop"] = dict(which=self.over_budget(), t=time.time())
            tmp = self.path + ".tmp"
            with open(tmp, "w") as f:
                json.dump(d, f, indent=1)
            os.replace(tmp, self.path)


def serve(upstream, kind, log_dir, port=0, budget_in=None, budget_out=None, gateway_file=None, watch_parent=True,
          allow_files=False):
    up = urllib.parse.urlsplit(upstream.rstrip("/"))
    base_path = up.path.rstrip("/")
    ulog = open(os.path.join(log_dir, USAGE_LOG), "a")
    llock = threading.Lock()
    totals = Totals(os.path.join(log_dir, TOTALS), budget_in, budget_out)
    opencode_session = "lffbench-" + uuid.uuid4().hex  # one per gateway, i.e. per run

    def log(rec):
        with llock:
            ulog.write(json.dumps(rec, default=str) + "\n")
            ulog.flush()
        totals.add(rec)

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _refuse(self, code, reason, detail):
            body = json.dumps({"error": {"type": "lff_gateway_refused", "code": reason,
                                         "message": f"refused by the benchmark's model gateway: {detail}"}}).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _read_body(self):
            if "chunked" in (self.headers.get("Transfer-Encoding") or "").lower():
                out = b""
                while True:
                    n = int(self.rfile.readline().split(b";")[0].strip() or b"0", 16)
                    if n == 0:
                        self.rfile.readline()
                        return out
                    out += self.rfile.read(n)
                    self.rfile.readline()
                    if len(out) > MAX_BODY:
                        raise ValueError("body too large")
            n = int(self.headers.get("Content-Length") or 0)
            if n < 0 or n > MAX_BODY:
                raise ValueError("bad Content-Length")
            return self.rfile.read(n) if n else b""

        def _handle(self):
            t0 = time.time()
            path = self.path
            rel = path[len(base_path):] if base_path and path.startswith(base_path + "/") else (
                path if not base_path else None)
            rec = dict(t=t0, method=self.command, path=path.split("?", 1)[0][:200])
            try:
                raw = self._read_body()
            except Exception as ex:
                rec.update(refused="body_unreadable", note=str(ex)[:100])
                log(rec)
                return self._refuse(400, "body_unreadable", "unreadable request body")
            if rel is None:
                reason, info = "path_not_allowed", {}
            else:
                reason, info = check_request(kind, self.command, rel, self.headers, raw, allow_files)
            if reason is None and totals.d["budget_stop"] is not None and self.command == "POST":
                reason = "budget_stop"
            rec.update(info, req_bytes=len(raw))
            if reason:
                rec["refused"] = reason
                log(rec)
                detail = dict(harness_probe="not a model call", path_not_allowed="not a model-API call",
                              server_tool="tool types run by the provider: " + ",".join(info.get("refused_tool_types", [])),
                              provider_side_field="provider-side fields: " + ",".join(info.get("provider_side_fields", [])),
                              remote_fetch="the provider would fetch an http(s) address", body_unreadable="unreadable body",
                              budget_stop="token budget of this run used up")[reason]
                return self._refuse(404 if reason == "harness_probe" else 403, reason, detail)
            hdrs = {k: v for k, v in self.headers.items() if k.lower() not in HOP}
            hdrs["Accept-Encoding"] = "identity"
            if up.hostname == "opencode.ai" and not any(k.lower() == "x-opencode-session" for k in hdrs):
                hdrs["x-opencode-session"] = opencode_session  # OpenCode Go refuses requests without one
            if raw or self.command == "POST":
                hdrs["Content-Length"] = str(len(raw))
            conn = None
            try:
                conn, absolute = upstream_connection(up)
                target = f"{up.scheme}://{up.netloc}{path}" if absolute else path
                conn.request(self.command, target, body=raw if raw or self.command == "POST" else None, headers=hdrs)
                resp = conn.getresponse()
            except Exception as ex:
                rec.update(status=None, error=f"{type(ex).__name__}: {ex}"[:300], dur_s=round(time.time() - t0, 2))
                log(rec)
                if conn is not None:
                    conn.close()
                body = json.dumps({"error": {"type": "lff_gateway_upstream", "message": "upstream unreachable"}}).encode()
                self.send_response(502)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            ctype = resp.getheader("Content-Type", "")
            tap = UsageTap(kind, ctype)
            self.send_response(resp.status)
            for k, v in resp.getheaders():
                if k.lower() not in HOP:
                    self.send_header(k, v)
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            n_out, logged = 0, False
            try:
                while True:
                    chunk = resp.read1(65536) if hasattr(resp, "read1") else resp.read(65536)
                    if not chunk:
                        break
                    tap.feed(chunk)
                    n_out += len(chunk)
                    self.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk))
                    self.wfile.flush()
                # record before the last chunk: a client holding the whole response finds its tokens counted
                rec.update(status=resp.status, resp_bytes=n_out, usage=tap.close(), dur_s=round(time.time() - t0, 2))
                log(rec)
                logged = True
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                rec["client_disconnected"] = True
            finally:
                conn.close()
                if not logged:
                    rec.update(status=resp.status, resp_bytes=n_out, usage=tap.close(),
                               dur_s=round(time.time() - t0, 2))
                    log(rec)

        do_GET = do_POST = do_PUT = do_DELETE = do_PATCH = do_HEAD = _handle

    srv = ThreadingHTTPServer(("127.0.0.1", port), H)
    srv.daemon_threads = True
    url = f"http://127.0.0.1:{srv.server_address[1]}{base_path}"
    gfile = gateway_file or os.path.join(log_dir, GATEWAY_FILE)
    tmp = gfile + ".tmp"
    with open(tmp, "w") as f:
        json.dump(dict(url=url, port=srv.server_address[1], pid=os.getpid(), kind=kind, upstream_host=up.hostname), f)
    os.replace(tmp, gfile)
    if watch_parent:
        ppid = os.getppid()

        def watch():
            while os.getppid() == ppid:
                time.sleep(2)
            srv.shutdown()
        threading.Thread(target=watch, daemon=True).start()
    try:
        srv.serve_forever(poll_interval=0.5)
    finally:
        srv.server_close()


def start_model_gateway(upstream, kind, log_dir, budget_in=None, budget_out=None, python=None, timeout_s=30,
                        allow_files=False):
    """Start a gateway for one run (child of the caller) and wait until it listens. -> (Popen, info dict with url).
    The caller stops it with stop_model_gateway()."""
    gfile = os.path.join(log_dir, GATEWAY_FILE)
    if os.path.exists(gfile):
        os.remove(gfile)
    argv = [python or sys.executable, os.path.abspath(__file__), "--upstream", upstream, "--kind", kind,
            "--log-dir", log_dir]
    if budget_in is not None:
        argv += ["--budget-in", str(int(budget_in))]
    if budget_out is not None:
        argv += ["--budget-out", str(int(budget_out))]
    if allow_files:
        argv.append("--allow-files")
    err = open(os.path.join(log_dir, "model_gateway_stderr.txt"), "ab")
    p = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=err, stderr=err)
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if p.poll() is not None:
            raise RuntimeError(f"model gateway exited with code {p.returncode}; see {log_dir}/model_gateway_stderr.txt")
        if os.path.exists(gfile):
            return p, json.load(open(gfile))
        time.sleep(0.05)
    stop_model_gateway(p)
    raise RuntimeError(f"model gateway did not start within {timeout_s} s")


def stop_model_gateway(p):
    if p is None or p.poll() is not None:
        return
    p.terminate()
    try:
        p.wait(timeout=10)
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait()


def read_totals(log_dir):
    try:
        return json.load(open(os.path.join(log_dir, TOTALS)))
    except (OSError, ValueError):
        return None


def flagged(totals):
    """Refusals worth a look (refused_paths / refused_server_tools / refused_bodies), probes excluded."""
    if not totals:
        return []
    return [k for k in ("refused_paths", "refused_server_tools", "refused_fields", "refused_remote_fetch",
                        "refused_bodies", "refused_budget") if totals.get(k)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--upstream", required=True, help="the model API base URL the harness would otherwise call")
    ap.add_argument("--kind", required=True, choices=sorted(ALLOWED_PATHS))
    ap.add_argument("--log-dir", required=True)
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--budget-in", type=int, default=None, help="stop forwarding once this many input tokens were used")
    ap.add_argument("--budget-out", type=int, default=None, help="... output tokens (reasoning included)")
    ap.add_argument("--no-watch-parent", action="store_true")
    ap.add_argument("--allow-files", action="store_true", help="also forward the provider's Files API (FILE_PATHS)")
    a = ap.parse_args()
    serve(a.upstream, a.kind, a.log_dir, port=a.port, budget_in=a.budget_in, budget_out=a.budget_out,
          watch_parent=not a.no_watch_parent, allow_files=a.allow_files)


if __name__ == "__main__":
    main()
