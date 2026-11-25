"""LFF-Bench Python client: the three agent tools of one episode, for any agent harness that is not an MCP client.

Only the standard library; it never imports the simulator. It talks to the episode's tool gateway
(scripts/tool_gateway.py), which runs next to the robot server and owns the per-attempt tool-call budget, the jailed
shell and the workspace images. A harness registers the three tools with the schemas from tool_specs() and calls
them through a Session:

    from lffbench_client import Session
    s = Session.from_env()                       # LFF_GATEWAY_URL, LFF_GATEWAY_TOKEN (set by the launcher)
    first = s.first_message()                    # README + first status, as every harness gets it
    tools = s.tool_specs("openai_responses")     # or raw / mcp / anthropic / openai_chat
    r = s.robot("move_eef x=0.5 y=0.0 z=0.2")    # -> ToolResult
    r.json()                                     # the robot server's reply as a dict
    s.view_images(["obs/s001_agentview.jpg"]).images   # [(mime, bytes)]

A ToolResult's content is the list a model should see, in MCP form (text items and base64 image items); finished
says that the episode is over (stop calling tools). Nothing here can reset the scene or read the verdict: the only
feedback is what the robot server writes into the tool results.
"""
import base64
import dataclasses
import json
import os
import urllib.error
import urllib.parse
import urllib.request

__all__ = ["Session", "ToolResult", "GatewayError", "STYLES"]
__version__ = "0.1.0"

STYLES = ("raw", "mcp", "anthropic", "openai_responses", "openai_chat")


class GatewayError(RuntimeError):
    pass


@dataclasses.dataclass
class ToolResult:
    content: list            # [{"type": "text", "text"} | {"type": "image", "mimeType", "data" (base64)}]
    is_error: bool
    finished: bool           # the episode is over: stop calling tools and report
    calls_in_attempt: int    # tool calls used in the current attempt (after an automatic finish: 0)

    @property
    def text(self):
        """All text items, joined by newlines."""
        return "\n".join(c["text"] for c in self.content if c.get("type") == "text")

    def json(self):
        """The first text item parsed as JSON (robot / shell / view_images replies are JSON objects)."""
        for c in self.content:
            if c.get("type") == "text":
                return json.loads(c["text"])
        raise ValueError("no text item")

    @property
    def images(self):
        """[(mime type, bytes)] of the image items."""
        return [(c["mimeType"], base64.b64decode(c["data"])) for c in self.content if c.get("type") == "image"]


class Session:
    """One episode's tools through its gateway. face labels this access path in the gateway transcript."""

    def __init__(self, url, token, face="sdk", timeout_s=900.0):
        self.url, self.token, self.face, self.timeout_s = url.rstrip("/"), token, face, timeout_s
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # loopback: never via a proxy

    @classmethod
    def from_env(cls, face="sdk", **kw):
        url, token = os.environ.get("LFF_GATEWAY_URL"), os.environ.get("LFF_GATEWAY_TOKEN")
        if not url or not token:
            raise GatewayError("LFF_GATEWAY_URL / LFF_GATEWAY_TOKEN are not set")
        return cls(url, token, face=face, **kw)

    @classmethod
    def from_gateway_file(cls, path, face="sdk", **kw):
        """gateway.json written by the gateway in the run's log dir (launchers only; harness processes get env vars)."""
        d = json.load(open(path))
        return cls(d["url"], d["token"], face=face, **kw)

    # ------------------------------------------------------------------------------------------------ http
    def _request(self, method, path, body=None):
        req = urllib.request.Request(self.url + path, method=method,
                                     data=None if body is None else json.dumps(body).encode(),
                                     headers={"Authorization": f"Bearer {self.token}", "X-LFF-Face": self.face,
                                              "Content-Type": "application/json"})
        try:
            with self._opener.open(req, timeout=self.timeout_s) as r:
                return r.read(), r.headers.get("Content-Type", "")
        except urllib.error.HTTPError as e:
            raise GatewayError(f"{method} {path}: HTTP {e.code}: {e.read()[:500].decode('utf-8', 'replace')}") from None
        except urllib.error.URLError as e:
            raise GatewayError(f"{method} {path}: {e.reason}") from None

    def _get_json(self, path):
        return json.loads(self._request("GET", path)[0])

    # ------------------------------------------------------------------------------------------------ tools
    def call(self, name, arguments=None):
        raw, _ = self._request("POST", "/tool", dict(name=name, arguments=arguments or {}))
        d = json.loads(raw)
        return ToolResult(content=d["content"], is_error=bool(d["is_error"]), finished=bool(d["finished"]),
                          calls_in_attempt=d.get("calls_in_attempt"))

    def robot(self, command):
        """One robot command, exactly as in the instructions (e.g. 'status', 'move_eef x=0.5 z=0.2', 'finish ...')."""
        return self.call("robot", dict(command=command))

    def shell(self, command):
        """A bash command in the episode workspace (jailed: no network, nothing outside the workspace)."""
        return self.call("shell", dict(command=command))

    def view_images(self, paths):
        """Image files of the workspace (e.g. obs/s001_agentview.jpg); the images come back as image items."""
        return self.call("view_images", dict(paths=list(paths)))

    # ------------------------------------------------------------------------------------------------ instructions
    def tool_specs(self, style="raw"):
        """The three tool schemas with the reference descriptions, in one of STYLES."""
        if style not in STYLES:
            raise ValueError(f"style must be one of {STYLES}")
        return self._get_json("/tool_specs?style=" + urllib.parse.quote(style))["tools"]

    def readme(self):
        return self._request("GET", "/readme")[0].decode("utf-8")

    def first_message(self):
        """Preamble + README + first status report: the first user message every harness gets."""
        return self._request("GET", "/first_message")[0].decode("utf-8")

    def health(self):
        return self._get_json("/health")

    def status(self):
        """robot_server's `status` for the harness's own loop (e.g. a "continue" nudge that names the attempt): not
        a tool call of the model, not counted in the per-attempt budget. Never show it to the model as a tool result."""
        return self._get_json("/status")
