"""Run one robot_server session (style la) with one agent harness through its adapter (lffbench/harnesses).

  python scripts/harness_run.py --harness claude_code --session runs/<...>/session.json --model claude-sonnet-5-5 --effort high
  python scripts/harness_run.py --harness codex       --session ... --model gpt-6-astra --effort high
  python scripts/harness_run.py --harness ours        --session ... --provider anthropic --model ... --effort high

Harnesses: ours (scripts/api_player.py, unchanged), claude_code (--bare), claude_code_full (no --bare; main table),
codex (main table). Native harnesses get the reference driver's instructions + first status report as their first user
message (byte-identical README), only our MCP server (scripts/mcp_robot_server.py) as tools, a one-time HOME / config
dir, an opaque work dir /tmp/lffrun/<12 hex> and a process environment that is exactly a whitelist.

API variables (never inherited from the calling Claude Code / Codex session):
  claude_code*: --claude-auth oauth (default for claude_code_full): a Claude subscription, the long-lived token of
                `claude setup-token` from LFF_CLAUDE_OAUTH_TOKEN or the KEY=value file LFF_CLAUDE_OAUTH_FILE (key
                LFF_CLAUDE_OAUTH_TOKEN or CLAUDE_CODE_OAUTH_TOKEN), passed as CLAUDE_CODE_OAUTH_TOKEN;
                --claude-auth apikey (default and only choice for claude_code, which is --bare): key
                LFF_ANTHROPIC_API_KEY or ANTHROPIC_API_KEY;
                endpoint --api-base-url or LFF_ANTHROPIC_BASE_URL (default: the CLI's own default, the official API)
  codex:        --codex-provider deepseek: DeepSeek's Responses endpoint (https://api.deepseek.com/), key
                LFF_DEEPSEEK_API_KEY or DEEPSEEK_API_KEY (passed to Codex as its provider's OPENAI_API_KEY);
                --codex-provider opencode: OpenCode Go's Responses endpoint (OPENCODE_GO_URL), key LFF_OPENCODE_API_KEY
                or OPENCODE_API_KEY (the model gateway adds the x-opencode-session header OpenCode Go requires);
                --codex-auth chatgpt (default): the ChatGPT subscription login of LFF_CODEX_AUTH_HOME / CODEX_HOME
                (a copy of its auth.json, no API key; endpoint the ChatGPT Codex backend unless --api-base-url);
                --codex-auth apikey: key LFF_OPENAI_API_KEY or OPENAI_API_KEY; endpoint --api-base-url,
                LFF_OPENAI_BASE_URL or OPENAI_BASE_URL (as api_player), else https://api.openai.com/v1
  ours:         as api_player.py (its own environment)

Writes into the run's log dir: contract.json, first_message.txt, harness.json (harness name, version, argv with the
first message replaced by its sha256, env key names, contract_sha256, first_message_sha256, config_sha256, preflight
result), harness_preflight.json (full normalised fingerprint), the native event stream, trajectory.jsonl,
harness_audit.json. Exit codes: 0 done, 2 refused at launch (fail-closed), 3 harness error, 143 stopped.
"""
import argparse
import json
import os
import signal
import sys
import time
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lffbench.harnesses import NAMES, PROVIDER, EpisodeSpec, HarnessRefused, get_adapter, render_first_message  # noqa: E402
from lffbench.harnesses import contract as C  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from api_player import MAX_NO_TOOL, call_server, continue_nudge  # noqa: E402
from tool_gateway import start_gateway, stop_gateway  # noqa: E402
import model_gateway as MG  # noqa: E402

ANTHROPIC_API = "https://api.anthropic.com"


def claude_oauth_token():
    """The subscription token for claude_code_full --claude-auth oauth: LFF_CLAUDE_OAUTH_TOKEN, else the KEY=value
    file LFF_CLAUDE_OAUTH_FILE. Never CLAUDE_CODE_OAUTH_TOKEN of the calling environment (that may be the calling
    Claude Code session's own login)."""
    tok = os.environ.get("LFF_CLAUDE_OAUTH_TOKEN")
    if tok:
        return tok.strip()
    path = os.environ.get("LFF_CLAUDE_OAUTH_FILE")
    if path and os.path.isfile(path):
        for line in open(path):
            k, _, v = line.strip().partition("=")
            if k.strip().removeprefix("export ").strip() in ("LFF_CLAUDE_OAUTH_TOKEN", "CLAUDE_CODE_OAUTH_TOKEN") and v:
                return v.strip().strip("'\"")
    raise SystemExit("claude --claude-auth oauth: no token; run `claude setup-token` and put LFF_CLAUDE_OAUTH_TOKEN=... "
                     "into the file named by LFF_CLAUDE_OAUTH_FILE (or export LFF_CLAUDE_OAUTH_TOKEN)")


def default_claude_auth(harness):
    return "apikey" if harness == "claude_code" else "oauth"


def api_env_for(harness, base_url, codex_auth="apikey", claude_auth="apikey", codex_provider="openai"):
    """-> (variables passed to the harness, endpoint or None, endpoint label for harness.json). Endpoints are never
    written to the logs, only where they came from."""
    if harness.startswith("claude_code"):
        e = {}
        if claude_auth == "oauth":
            e["CLAUDE_CODE_OAUTH_TOKEN"] = claude_oauth_token()
        else:
            key = os.environ.get("LFF_ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_API_KEY")
            if key:
                e["ANTHROPIC_API_KEY"] = key
        url = base_url or os.environ.get("LFF_ANTHROPIC_BASE_URL")
        if url:
            e["ANTHROPIC_BASE_URL"] = url
        dflt = "CLI default (official)" + (", subscription token" if claude_auth == "oauth" else "")
        return e, url, ("--api-base-url" if base_url else "LFF_ANTHROPIC_BASE_URL") if url else dflt
    if harness == "codex" and codex_provider == "deepseek":  # DeepSeek's own Responses endpoint, an API key
        key = os.environ.get("LFF_DEEPSEEK_API_KEY") or os.environ.get("DEEPSEEK_API_KEY")
        from lffbench.harnesses.codex import DEEPSEEK_URL
        return ({"OPENAI_API_KEY": key} if key else {}), base_url or DEEPSEEK_URL, \
            "--api-base-url" if base_url else "DeepSeek (DEEPSEEK_URL, key LFF_DEEPSEEK_API_KEY / DEEPSEEK_API_KEY)"
    if harness == "codex" and codex_provider == "opencode":  # OpenCode Go's Responses endpoint, an API key
        key = os.environ.get("LFF_OPENCODE_API_KEY") or os.environ.get("OPENCODE_API_KEY")
        from lffbench.harnesses.codex import OPENCODE_GO_URL
        return ({"OPENAI_API_KEY": key} if key else {}), base_url or OPENCODE_GO_URL, \
            "--api-base-url" if base_url else "OpenCode Go (OPENCODE_GO_URL, key LFF_OPENCODE_API_KEY / OPENCODE_API_KEY)"
    if harness == "codex" and codex_auth == "chatgpt":
        return {}, base_url, "--api-base-url" if base_url else "ChatGPT Codex backend (subscription login)"
    if harness == "codex":
        key = os.environ.get("LFF_OPENAI_API_KEY") or os.environ.get("OPENAI_API_KEY")
        src = ("--api-base-url" if base_url else "LFF_OPENAI_BASE_URL" if os.environ.get("LFF_OPENAI_BASE_URL")
               else "OPENAI_BASE_URL (same as api_player)" if os.environ.get("OPENAI_BASE_URL") else "official default")
        url = base_url or os.environ.get("LFF_OPENAI_BASE_URL") or os.environ.get("OPENAI_BASE_URL")
        return ({"OPENAI_API_KEY": key} if key else {}), url, src
    return {}, None, "api_player's own environment"


RESUME_RETRIES = 3  # a resumed CLI that exits before writing any event is started again (nothing reached the model)


def mcp_tool_state(log_dir):
    """-> (number of MCP tool calls so far, whether our MCP server saw the episode end) from mcp_transcript.jsonl."""
    n, finished = 0, False
    try:
        for line in open(os.path.join(log_dir, "mcp_transcript.jsonl")):
            try:
                d = json.loads(line)
            except ValueError:
                continue
            if d.get("ev") == "tool":
                n, finished = n + 1, bool(d.get("finished"))
    except OSError:
        pass
    return n, finished


def continue_episode(ad, h, ep, stop):
    """The CLI exited although the episode is not over (it ends when the model replies without a tool call): send
    the reference driver's nudge as a user turn, as api_player does after such a reply, and wait again. Same rule:
    after MAX_NO_TOOL nudges in a row without a tool call in between, the next such reply ends the run. -> log list."""
    out, no_tool, (n_calls, _) = [], 0, mcp_tool_state(ep.log_dir)
    deadline = h.t_start + h.spec.timeout_s
    while ad.can_resume and h.exit_reason == "exited" and not stop["flag"]:
        n, finished = mcp_tool_state(ep.log_dir)
        if finished:  # api_player stops here too, without a status call
            break
        try:  # the status call api_player makes for its nudge
            stx = json.loads(call_server(ep.port, ep.token, "status", {}))
        except Exception as e:
            out.append(dict(ev="status_failed", error=f"{type(e).__name__}: {e}"[:300], t=time.time()))
            break
        if stx.get("finished"):
            break
        no_tool = 1 if n > n_calls else no_tool + 1
        n_calls = n
        if no_tool > MAX_NO_TOOL:
            out.append(dict(ev="abort", reason=f"no tool call {no_tool} times", t=time.time()))
            break
        if time.time() >= deadline:
            h.exit_reason = "timeout"
            break
        msg = continue_nudge(ep.port, ep.token, stx)
        out.append(dict(ev="resume", message=msg, attempt=stx.get("attempt"), mcp_tool_calls=n, t=time.time()))
        for retry in range(RESUME_RETRIES + 1):
            size0 = os.path.getsize(h.spec.stdout_path) if os.path.exists(h.spec.stdout_path) else 0
            ad.resume(h, msg)
            ad.wait(h, timeout=max(1.0, deadline - time.time()))
            grew = os.path.exists(h.spec.stdout_path) and os.path.getsize(h.spec.stdout_path) > size0
            if h.exit_reason == "exited" or grew or stop["flag"] or retry == RESUME_RETRIES \
                    or time.time() + 30 >= deadline:
                break
            # the resumed CLI exited before writing any event (e.g. the MCP handshake timed out on a loaded
            # machine), so nothing reached the model: start the same resume again
            out.append(dict(ev="resume_retry", exit_reason=h.exit_reason, t=time.time()))
            time.sleep(30)
    return out


def model_upstream(harness, url, codex_auth):
    """-> (gateway kind, the model API the harness would call without the gateway)."""
    if harness.startswith("claude_code"):
        return "anthropic", url or ANTHROPIC_API
    from lffbench.harnesses.codex import CHATGPT_BACKEND, OFFICIAL_API
    return "openai", url or (CHATGPT_BACKEND if codex_auth == "chatgpt" else OFFICIAL_API)


def plain_config_sha256(ad, spec, ep, mg):
    """config_sha256 as if the harness called its model API directly: the model gateway is plumbing (like the
    proxy variables, base.py PROXY_KEYS), so runs with and without it keep the same configuration hash."""
    if not mg:
        return ad.config_sha256(spec, ep)
    import copy
    s2 = copy.copy(spec)
    s2.argv = [a.replace(mg["url"], mg["upstream"]) if isinstance(a, str) else a for a in spec.argv]
    s2.env = {k: (v.replace(mg["url"], mg["upstream"]) if isinstance(v, str) else v) for k, v in spec.env.items()}
    return ad.config_sha256(s2, ep)


def write_json(path, d):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(d, f, indent=1, ensure_ascii=False, default=str)
    os.replace(tmp, path)


def run(a, adapter_kw=None):
    """Returns (exit code, harness.json dict). adapter_kw overrides adapter construction (self-check)."""
    provider = a.provider or PROVIDER.get(a.harness, "")
    ep = EpisodeSpec.from_session(a.session, a.model, a.effort, provider)
    contract, csha = C.write_contract(ep.log_dir)
    mg_box = {}  # the model gateway process, stopped whatever happens below
    try:
        return _run(a, adapter_kw, provider, ep, csha, mg_box)
    finally:
        MG.stop_model_gateway(mg_box.get("proc"))


def _run(a, adapter_kw, provider, ep, csha, mg_box):
    mg = None
    if adapter_kw is None:
        a.codex_auth = getattr(a, "codex_auth", None) or "chatgpt"
        claude_auth = getattr(a, "claude_auth", None) or default_claude_auth(a.harness)
        if getattr(a, "codex_provider", "openai") in ("deepseek", "opencode"):
            a.codex_auth = "apikey"  # no subscription login for DeepSeek / OpenCode Go
        api_env, url, endpoint = api_env_for(a.harness, a.api_base_url, getattr(a, "codex_auth", "apikey"),
                                             claude_auth, getattr(a, "codex_provider", "openai"))
        if a.harness != "ours" and not getattr(a, "no_model_gateway", False):
            # the harness reaches its model API only through the model gateway (scripts/model_gateway.py)
            kind, upstream = model_upstream(a.harness, url, a.codex_auth)
            mg_box["proc"], mginfo = MG.start_model_gateway(upstream, kind, ep.log_dir,
                                                            getattr(a, "token_budget_in", None),
                                                            getattr(a, "token_budget_out", None))
            mg = dict(url=mginfo["url"], upstream=upstream, kind=kind, upstream_host=mginfo["upstream_host"],
                      pid=mginfo["pid"])
            url = mg["url"]
            if a.harness.startswith("claude_code"):
                api_env["ANTHROPIC_BASE_URL"] = url
        adapter_kw = dict(timeout_s=a.timeout)
        if a.harness.startswith("claude_code"):
            adapter_kw.update(api_env=api_env, max_budget_usd=a.max_budget_usd, allow_unpinned=a.allow_unpinned,
                              auth=claude_auth)
        elif a.harness == "codex":
            adapter_kw.update(api_env=api_env, base_url=url, allow_unpinned=a.allow_unpinned, auth=a.codex_auth,
                              catalog=a.codex_catalog)
        if getattr(a, "jail", False):
            if a.harness == "ours":
                raise SystemExit("--jail is for native harnesses")
            adapter_kw["jail"] = True
        elif a.harness == "ours":  # the reference driver needs the provider; the CLI adapters take none
            adapter_kw.update(provider=provider)
    else:
        endpoint = "set by the caller (self-check)"
    ad = get_adapter(a.harness, **adapter_kw)
    ver = ad.version()
    hj_path = os.path.join(ep.log_dir, "harness.json")
    hj = dict(harness=ad.name, version=ver.get("version"), binary=ver.get("binary"), model=a.model, effort=a.effort,
              provider=provider, capabilities={k: vars(c) for k, c in ad.capabilities.items()},
              contract_sha256=csha, task=ep.task, seed=ep.seed, api_endpoint_from=endpoint, status="preparing",
              t_prepare=time.time(), jail=ad.jail_info(), auth=ad.auth_info() if ad.name != "ours" else None,
              config=ad.config_info() if hasattr(ad, "config_info") else None,
              model_gateway=({k: mg[k] for k in ("kind", "upstream_host", "pid")} if mg else None))
    if ad.name == "ours":
        first = None
        spec = ad.prepare(ep)
    else:
        first, _ = render_first_message(ep)
        with open(os.path.join(ep.log_dir, "first_message.txt"), "w") as f:
            f.write(first)
        spec = ad.prepare(ep, first, **(dict(reuse_state=a.reuse_state) if getattr(a, "reuse_state", None) else {}))
        hj["first_message_sha256"] = C.sha256_text(first)
    hj.update(argv=ad.logged_argv(spec), cwd=spec.cwd, env_keys=sorted(spec.env),
              env_mode="exact whitelist (Popen env=, same as env -i)" if ad.name != "ours" else "inherited (own code)",
              state_dirs=spec.state_dirs, config_sha256=plain_config_sha256(ad, spec, ep, mg), status="launching")
    write_json(hj_path, hj)
    h, code, gw = None, 0, None
    stop = dict(flag=False)

    def on_term(*_):
        stop["flag"] = True
        if h is not None and h.proc is not None:
            ad.kill(h)
    signal.signal(signal.SIGTERM, on_term)
    try:
        if (ad.uses_mcp or ad.uses_gateway) and not getattr(a, "no_gateway", False):  # the episode's tools, for
            # every MCP process of the run / every SDK client of a non-MCP adapter (base.HarnessAdapter.uses_gateway)
            gw, ginfo = start_gateway(ep.session_path)
            hj["gateway"] = dict(url=ginfo["url"], pid=ginfo["pid"])
        try:
            h = ad.launch(spec, ep, skip_preflight=getattr(a, "skip_preflight", False))
        except HarnessRefused as e:
            pre = dict(spec.preflight or {})
            hj.update(status="refused", refused=str(e), preflight={k: v for k, v in pre.items() if k != "fingerprint"})
            write_json(hj_path, hj)
            print("REFUSED:", e, flush=True)
            return 2, hj
        pre = dict(spec.preflight or {})
        if "fingerprint" in pre:
            write_json(os.path.join(ep.log_dir, "harness_preflight.json"), pre)
        hj.update(status="running", pid=h.pid, env_observed_keys=h.env_observed_keys, t_start=h.t_start,
                  preflight={k: v for k, v in pre.items() if k != "fingerprint"}, init=h.info.get("init"))
        write_json(hj_path, hj)
        ad.wait(h)
        cont = [] if getattr(a, "no_continue", False) else continue_episode(ad, h, ep, stop)
        if cont:
            hj["continuation"] = cont
            write_json(hj_path, hj)
        if stop["flag"]:
            h.exit_reason, code = "stopped", 143
        tw = ad.collect(h)
        au = ad.audit(h)
        if ad.name == "ours" and spec.first_message:
            hj["first_message_sha256"] = C.sha256_text(spec.first_message)
        hj.update(status="done" if code == 0 else "stopped", exit_code=h.exit_code, exit_reason=h.exit_reason,
                  t_end=h.t_end, wall_s=round(h.t_end - h.t_start, 1), audit_ok=au.get("ok"),
                  violations=au.get("violations"), final_metrics=(tw.final or {}).get("final_metrics"))
        if mg:  # refusals do not void the trial; they flag it for a look (scripts/model_gateway.py)
            tot = MG.read_totals(ep.log_dir) or {}
            hj["model_gateway"].update({k: tot.get(k) for k in MG.Totals.KEYS}, tokens=tot.get("tokens"),
                                       models=tot.get("models"), budget_stop=tot.get("budget_stop"))
            hj["review_flags"] = ["model_gateway:" + k for k in MG.flagged(tot)] + (
                ["model_gateway:other_model"] if set(tot.get("models") or {}) - {a.model} else [])
        if code == 0 and h.exit_code not in (0, None):
            code = 3
        write_json(hj_path, hj)
        return code, hj
    except Exception as e:
        hj.update(status="error", error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc()[-3000:])
        write_json(hj_path, hj)
        if h is not None and h.proc is not None and h.proc.poll() is None:
            ad.kill(h)
        return 3, hj
    finally:
        stop_gateway(gw)
        if not getattr(a, "keep_run_dir", False):
            ad.cleanup(spec)


def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--harness", required=True, choices=NAMES)
    ap.add_argument("--session", required=True)
    ap.add_argument("--provider", default=None, help="ours: openai / anthropic / gemini / chat")
    ap.add_argument("--model", required=True)
    ap.add_argument("--effort", default="high")
    ap.add_argument("--api-base-url", default=None)
    ap.add_argument("--codex-auth", default=None, choices=["chatgpt", "apikey"],
                    help="Codex authentication: chatgpt (default; a ChatGPT subscription login) or apikey")
    ap.add_argument("--claude-auth", default=None, choices=["oauth", "apikey"],
                    help="claude_code*: subscription token (default for claude_code_full) or an API key (claude_code, "
                         "--bare, takes only an API key); see above")
    ap.add_argument("--codex-provider", default="openai", choices=["openai", "deepseek", "opencode"],
                    help="codex: model provider; deepseek = DeepSeek's Responses endpoint with LFF_DEEPSEEK_API_KEY / "
                         "DEEPSEEK_API_KEY, opencode = OpenCode Go's with LFF_OPENCODE_API_KEY / OPENCODE_API_KEY "
                         "(both imply --codex-auth apikey)")
    ap.add_argument("--codex-catalog", default="generic", choices=["generic", "native"],
                    help="codex: model catalog, the main table's shared configuration (default) or Codex's native "
                         "one (control); see lffbench/harnesses/codex.py")
    ap.add_argument("--max-budget-usd", type=float, default=None, help="claude_code*: --max-budget-usd")
    ap.add_argument("--timeout", type=float, default=10800)
    ap.add_argument("--allow-unpinned", action="store_true",
                    help="launch even if no pin exists for this version / model / effort (the preflight still runs)")
    ap.add_argument("--keep-run-dir", action="store_true", help="do not delete the one-time dirs (debugging)")
    ap.add_argument("--no-gateway", action="store_true",
                    help="native harnesses: run the tools inside each MCP server process instead of the episode's "
                         "tool gateway (scripts/tool_gateway.py; same ToolCore, budget carried over via the transcript)")
    ap.add_argument("--no-model-gateway", action="store_true",
                    help="native harnesses: call the model API directly instead of through the run's model gateway "
                         "(scripts/model_gateway.py: model calls only, provider-side tools refused, tokens counted)")
    ap.add_argument("--token-budget-in", type=int, default=None,
                    help="model gateway: refuse further model calls once this many input tokens were used (cached "
                         "input counts in full)")
    ap.add_argument("--token-budget-out", type=int, default=None,
                    help="model gateway: ... output tokens (reasoning included)")
    ap.add_argument("--no-continue", action="store_true",
                    help="do not resume a CLI that exited before the episode was over (self-check / debugging)")
    ap.add_argument("--jail", action="store_true",
                    help="native harnesses: run the CLI in the native-harness jail (jail/setup_harness_jail.sh): as uid 65534, no host "
                         "path visible, MCP server outside behind a socket relay")
    return ap


def main():
    code, hj = run(parser().parse_args())
    print(json.dumps({k: hj.get(k) for k in ("harness", "status", "exit_reason", "audit_ok", "violations",
                                             "contract_sha256", "final_metrics")}, default=str), flush=True)
    sys.exit(code)


if __name__ == "__main__":
    main()
