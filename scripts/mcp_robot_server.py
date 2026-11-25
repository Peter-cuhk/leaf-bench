"""MCP server (stdio) exposing one robot_server session to a native agent harness (Claude Code, Codex, Gemini CLI, ...).

The tools are exactly the unified harness's LA tools (scripts/api_player.py): `robot`, `shell` (jailed, in the episode
workspace) and `view_images` (returned as MCP image content), with the same per-attempt tool-call budget: when it is
used up the attempt is finished automatically and the result is appended to that call's output. So a native harness
and the API harness see the same README, tools and limits; only the agent loop around them differs.

  python scripts/mcp_robot_server.py --session runs/<...>/session.json
  python scripts/mcp_robot_server.py --schema-only     (launch preflight: same tools/list, no session, every call fails)
Every call is logged to <log dir>/mcp_transcript.jsonl (the first line lists the names of the environment variables the
harness passed to this process, for the harness self-check). Nothing but JSON-RPC goes to stdout.
The tools themselves are scripts/tool_gateway.py's ToolCore: through the episode's tool gateway when the launcher
started one (gateway.json in the log dir), otherwise in this process.
"""
import argparse
import json
import os
import sys
import time
import traceback

ENV_AT_START = dict(os.environ)  # what the harness passed (before our own imports touch the environment)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "client"))
from api_player import SHELL_TOOL, TOOL_LA, VIEW_TOOL_LA  # noqa: E402
from lffbench_client import Session as Client  # noqa: E402
from tool_gateway import GATEWAY_FILE, ToolCore  # noqa: E402

PROTOCOL_VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")
TOOLS = [TOOL_LA, SHELL_TOOL, VIEW_TOOL_LA]


class Session:
    """One episode's tools. With a tool gateway (scripts/tool_gateway.py, started by harness_run.py; its gateway.json is
    in the run's log dir) every call goes to the gateway, which owns the per-attempt budget for the whole episode, also
    across the MCP processes of a resumed CLI. Without one, the same ToolCore runs in this process and the budget is
    carried over from mcp_transcript.jsonl. Either way the tool outputs are the gateway's ToolCore's, byte for byte."""

    def __init__(self, session_path):
        self.log_dir = os.path.dirname(os.path.abspath(session_path))
        tpath = os.path.join(self.log_dir, "mcp_transcript.jsonl")
        gfile = os.path.join(self.log_dir, GATEWAY_FILE)
        self.gateway = Client.from_gateway_file(gfile, face="mcp") if os.path.exists(gfile) else None
        self.core = None if self.gateway else ToolCore(session_path, carry_from=tpath)
        self.calls_in_attempt = self.core.calls_in_attempt if self.core else None
        self.finished = self.core.finished if self.core else False
        self.tlog = open(tpath, "a")

    def log(self, d):
        d["t"] = time.time()
        self.tlog.write(json.dumps(d, ensure_ascii=False) + "\n")
        self.tlog.flush()

    def call(self, name, args):
        """-> (MCP content list, is_error)"""
        if self.core is not None:
            content, err = self.core.call(name, args)
            self.calls_in_attempt, self.finished = self.core.calls_in_attempt, self.core.finished
            return content, err
        r = self.gateway.call(name, args)
        self.calls_in_attempt, self.finished = r.calls_in_attempt, r.finished
        return r.content, r.is_error


class SchemaOnly:
    """No robot session: the harness preflight only needs tools/list (byte-identical to a real session)."""
    finished = False

    def log(self, d):
        pass

    def call(self, name, args):
        return [dict(type="text", text="schema-only preflight server: no robot session")], True


def serve(sess):
    def send(obj):
        sys.stdout.write(json.dumps(obj) + "\n")
        sys.stdout.flush()

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            send(dict(jsonrpc="2.0", id=None, error=dict(code=-32700, message="parse error")))
            continue
        mid, method, params = msg.get("id"), msg.get("method"), msg.get("params") or {}
        if mid is None:  # notification (notifications/initialized, cancelled, ...)
            continue
        try:
            if method == "initialize":
                want = params.get("protocolVersion")
                result = dict(protocolVersion=want if want in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[0],
                              capabilities=dict(tools=dict(listChanged=False)),
                              serverInfo=dict(name="lffbench-robot", version="1.0"))
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = dict(tools=[dict(name=t["name"], description=t["description"], inputSchema=t["parameters"])
                                     for t in TOOLS])
            elif method == "tools/call":
                name, args = params.get("name"), params.get("arguments") or {}
                t0 = time.time()
                content, err = sess.call(name, args)
                sess.log(dict(ev="tool", name=name, arguments=args, dt=round(time.time() - t0, 2), is_error=err,
                              output=[c["text"] for c in content if c["type"] == "text"],
                              images=sum(1 for c in content if c["type"] == "image"), finished=sess.finished,
                              calls_in_attempt=getattr(sess, "calls_in_attempt", None)))
                result = dict(content=content, isError=err)
            else:
                send(dict(jsonrpc="2.0", id=mid, error=dict(code=-32601, message=f"method not found: {method}")))
                continue
            send(dict(jsonrpc="2.0", id=mid, result=result))
        except Exception as e:
            sess.log(dict(ev="error", method=method, error=traceback.format_exc()[-2000:]))
            send(dict(jsonrpc="2.0", id=mid, error=dict(code=-32603, message=f"{type(e).__name__}: {e}")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", help="session.json written by start_robot_session.sh (la style)")
    ap.add_argument("--schema-only", action="store_true", help="serve the tool list only (harness launch preflight)")
    a = ap.parse_args()
    if a.schema_only:
        serve(SchemaOnly())
        return
    if not a.session:
        ap.error("--session is required (or --schema-only)")
    sess = Session(a.session)
    import hashlib  # names + 8-hex sha256 of each value (enough to tell inherited from fresh values, reveals nothing)
    sess.log(dict(ev="start", session=a.session, pid=os.getpid(), env_keys=sorted(ENV_AT_START),
                  env_value_sha8={k: hashlib.sha256(v.encode()).hexdigest()[:8] for k, v in ENV_AT_START.items()}))
    serve(sess)


if __name__ == "__main__":
    main()
