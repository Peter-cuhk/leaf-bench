"""Helpers shared by api_batch.py and la_report.py: start one robot session, read a run's server log, results table."""
import collections
import json
import os
import socket
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS_DIR_DEFAULT = os.path.join(ROOT, "runs", "api")


def port_free(port):
    with socket.socket() as so:
        try:
            so.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def start_one(task, seed, mem, k, port, tag, perception="rgb", video=False, style="la", extra="", feedback="F1"):
    """Start a robot server + sandbox through scripts/start_robot_session.sh; returns (sandbox dir, log dir)."""
    env = dict(os.environ, LFF_RUNS_DIR=os.environ.get("LFF_RUNS_DIR", RUNS_DIR_DEFAULT), LFF_STYLE=style, LFF_EXTRA_ARGS=extra)
    out = subprocess.run(["bash", os.path.join(ROOT, "scripts", "start_robot_session.sh"), task, str(seed), mem, feedback,
                          str(port), "direct", str(k), tag, perception, "1" if video else "0"], capture_output=True, text=True,
                         env=env)
    kv = dict(line.split("=", 1) for line in out.stdout.strip().splitlines() if "=" in line and line.split("=")[0] in ("SANDBOX", "LOG"))
    if "SANDBOX" not in kv:
        raise RuntimeError(out.stdout + out.stderr)
    return kv["SANDBOX"], kv["LOG"]


def run_stats(r):
    """Attempts, first success and timing of one run from its robot server log (events.jsonl)."""
    ev = [json.loads(l) for l in open(os.path.join(r["log"], "events.jsonl"))]
    if r.get("only_attempt"):  # one attempt of a run (--memfree followup: attempt 1 of a history run)
        ev = [e for e in ev if e.get("attempt") == r["only_attempt"]]
    dones = [e for e in ev if e["ev"] == "done"]
    http = [e for e in ev if e["ev"] == "http"]
    calls = [e for e in ev if e["ev"] == "call"]
    first = next((d["attempt"] for d in dones if d["success"]), None)
    think = [h["think_s"] for h in http if h.get("think_s") is not None]
    srv = [h["server_s"] for h in http]
    t0 = http[0]["t_recv"] if http else None
    t1 = http[-1]["t_send"] if http else None
    return dict(attempts=len(dones), first_success=first, n_calls=len(calls), n_http=len(http),
                think_s=sum(think), server_s=sum(srv), wall_s=(t1 - t0) if t0 else None,
                think_per_cmd=(sum(think) / len(think)) if think else None,
                outcomes=[(d["attempt"], d["success"], d.get("feedback", "")) for d in dones])


def print_table(manifests):
    """Per (task, model): history runs (cond "harness": one agent, up to k attempts) succ@1 / succ@k, and the
    memory-free retries (cond "noharness": fresh single-attempt agents) @1 / @k. `manifests` is a list of
    {"runs": [...]} dicts whose runs carry task, seed, model, cond, rep, k and log."""
    rows = []
    for m in manifests:
        for r in m["runs"]:
            try:
                st = run_stats(r)
            except FileNotFoundError:
                continue
            rows.append(dict(r, **st))
    g = collections.defaultdict(lambda: dict(h=[], n=collections.defaultdict(list)))
    for x in rows:
        key = (x["task"], x["model"])
        if x["cond"] == "harness":
            g[key]["h"].append(x)
        else:
            g[key]["n"][x["seed"]].append(x)
    lines = ["| task | model | n | history @1 | history @k | memory-free @1 | memory-free @k | think s/cmd | cmds/attempt | wall min/run (history) |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    tot = collections.defaultdict(lambda: [0, 0, 0, 0, 0])
    for (task, model), d in sorted(g.items()):
        H = [x for x in d["h"] if x["attempts"] > 0]
        h1 = sum(1 for x in H if x["first_success"] == 1)
        hk = sum(1 for x in H if x["first_success"] is not None)
        seeds = [s for s, xs in d["n"].items() if all(x["attempts"] > 0 for x in xs)]
        n1 = sum(1 for s in seeds if sorted(d["n"][s], key=lambda x: x["rep"])[0]["first_success"])
        nk = sum(1 for s in seeds if any(x["first_success"] for x in d["n"][s]))
        allx = H + [x for s in seeds for x in d["n"][s] if not x.get("only_attempt")]  # attempt 1 counted in H
        th = [x["think_per_cmd"] for x in allx if x["think_per_cmd"]]
        cpa = [x["n_calls"] / max(x["attempts"], 1) for x in allx]
        wall = [x["wall_s"] / 60 for x in H if x["wall_s"]]
        f = lambda v: f"{sum(v) / len(v):.1f}" if v else "—"
        lines.append(f"| {task} | {model} | {len(H)}/{len(seeds)} | {h1}/{len(H)} | {hk}/{len(H)} | {n1}/{len(seeds)} | "
                     f"{nk}/{len(seeds)} | {f(th)} | {f(cpa)} | {f(wall)} |")
        t = tot[model]
        t[0] += h1; t[1] += hk; t[2] += len(H); t[3] += nk; t[4] += len(seeds)
    for model, t in tot.items():
        lines.append(f"| **all** | {model} | | {t[0]}/{t[2]} | {t[1]}/{t[2]} | | {t[3]}/{t[4]} | | | |")
    print("\n".join(lines))


def run_info(r):
    """Outcome string (S/F per attempt), command counts and wall time of one run from its robot server log."""
    ev = [json.loads(l) for l in open(os.path.join(r["log"], "events.jsonl"))]
    calls = [e for e in ev if e["ev"] == "call"]
    dones = [e for e in ev if e["ev"] == "done"]
    http = [e for e in ev if e["ev"] == "http"]
    acts_per_attempt = collections.Counter(e["attempt"] for e in calls if e["cmd"] in ("move_to", "open_gripper", "close_gripper")
                                           or (e["cmd"] == "move_eef" and (e.get("report") or {}).get("ok")))
    empty = sum(1 for d in dones if acts_per_attempt.get(d["attempt"], 0) == 0)
    closes = [e for e in calls if e["cmd"] == "close_gripper"
              or (e["cmd"] == "move_eef" and (e.get("args") or {}).get("gripper") == "close" and (e.get("report") or {}).get("ok"))]
    held = sum(1 for e in closes if (e.get("report") or {}).get("holding_object") or (e.get("raw") or {}).get("holding_object"))
    first = next((d["attempt"] for d in dones if d["success"]), None)
    wall = (http[-1]["t_send"] - http[0]["t_recv"]) / 60 if http else None
    return dict(outcomes="".join("S" if d["success"] else "F" for d in dones), attempts=len(dones), first=first,
                cmds=len(calls), closes=len(closes), held=held, empty=empty, wall=wall)
