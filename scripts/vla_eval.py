#!/usr/bin/env python3
"""Evaluate a visuomotor policy (VLA / WAM) on the benchmark (lffbench/vla.py).

  # one process per shard; the policy server runs elsewhere (any server speaking the openpi websocket protocol,
  # e.g. openpi's scripts/serve_policy.py; scripts/example_policy_server.py is a model-free example)
  python scripts/vla_eval.py run --policy ws://127.0.0.1:18000 --set sets/vla_heldout.txt --k 3 --out results/vla/<run> \
      --shard 0/8 --model-name <name>
  python scripts/vla_eval.py report results/vla/<run>

Each session writes <out>/<task>_s<seed>/summary.json and events.jsonl; a session with a summary.json is skipped, so a
rerun resumes. --tasks takes task:seed[,seed] items, --set a file of them (the sets/ format).
"""
import argparse
import hashlib
import json
import os
import sys
import time
import traceback

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

CAUSES = os.path.join(ROOT, "sets", "causes.json")


def parse_items(items):
    out = []
    for it in items:
        name, _, seeds = it.strip().partition(":")
        if not seeds:
            raise SystemExit(f"{it!r}: expected task:seed[,seed]")
        out += [(name, int(s)) for s in seeds.split(",")]
    return out


def read_set(path):
    return [line.strip() for line in open(path) if line.strip() and not line.startswith("#")]


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def causes():
    try:
        return json.load(open(CAUSES))["cause"]
    except OSError:
        return {}


class Video:
    """Frames at the replan rate, agentview next to wrist, written at real time speed."""

    def __init__(self, path, replan):
        import imageio
        self.w = imageio.get_writer(path, fps=max(1, round(20 / replan)), quality=7, macro_block_size=8)

    def add(self, t, obs):
        self.w.append_data(np.hstack([obs["observation/image"], obs["observation/wrist_image"]]))

    def close(self):
        self.w.close()


def make_policy(spec):
    from lffbench import vla
    if spec == "zero":
        return vla.ZeroPolicy()
    if spec.startswith("ws://"):
        return vla.WebsocketPolicy(spec)
    raise SystemExit(f"unknown --policy {spec!r}: use ws://host:port or zero")


def run_one(task_name, seed, a, policy, tasks):
    from lffbench import vla
    from lffbench.harnesses.contract import server_code_sha
    d = os.path.join(a.out, f"{task_name}_s{seed}")
    if os.path.exists(os.path.join(d, "summary.json")):
        return "skip"
    os.makedirs(d, exist_ok=True)
    task = tasks[task_name](cam_res=a.res)
    inst = task.sample_instance(seed)
    code_sha, code_files = server_code_sha(task_name)
    start = dict(ev="session_start", task=task_name, seed=seed, protocol=getattr(task, "protocol", "cross"),
                 level=task.level, category=task.category, cause=causes().get(task_name), instruction=vla.task_prompt(task, inst),
                 k=a.k, replan=a.replan, res=a.res, frame=a.frame, idle_s=a.idle_s, probe_every_s=a.probe_every_s,
                 send_step=a.send_step, max_steps=a.max_steps or vla.budget_steps(task), model_name=a.model_name, policy=str(a.policy),
                 policy_metadata=getattr(policy, "metadata", None), inst={k: v for k, v in inst.items() if not k.startswith("_")},
                 server_code_sha256=code_sha, server_code_files=code_files,
                 vla_sha256=sha256(os.path.join(ROOT, "lffbench", "vla.py")), time=time.time())
    with open(os.path.join(d, "events.jsonl"), "a") as log:
        def write(rec):
            log.write(json.dumps(rec, default=str) + "\n")
            log.flush()
        write(start)
        video = Video(os.path.join(d, "rollout.mp4"), a.replan) if a.video else None
        try:
            t0 = time.time()
            attempts = vla.run_session(task, inst, policy, k=a.k, max_steps=a.max_steps, replan=a.replan, res=a.res,
                                       frame=a.frame, idle_s=a.idle_s, probe_every_s=a.probe_every_s,
                                       send_step=a.send_step, on_frame=video.add if video else None,
                                       on_attempt=lambda r: write(dict(ev="done", **r)))
        finally:
            if video:
                video.close()
    succ = [r["success"] for r in attempts]
    first = next((r["attempt"] for r in attempts if r["success"]), None)
    first_any = next((r["attempt"] for r in attempts if r["success"] or r["first_success_step"] is not None), None)
    summary = {key: start[key] for key in ("task", "seed", "protocol", "level", "category", "cause", "k", "replan", "frame",
                                           "max_steps", "model_name", "policy_metadata", "server_code_sha256")}
    summary.update(status="ok", n_attempts=len(attempts), success_by_attempt=succ, first_success=first,
                   attempt1_success=bool(succ[0]), success=first is not None, first_success_any=first_any,
                   ended_by=[r["end"] for r in attempts], failure=[r["failure"] for r in attempts],
                   n_steps=[r["n_steps"] for r in attempts], infer_s_mean=[r["infer_s_mean"] for r in attempts],
                   wall_s=round(time.time() - t0, 2))
    tmp = os.path.join(d, "summary.json.tmp")
    json.dump(summary, open(tmp, "w"), indent=1, default=str)
    os.replace(tmp, os.path.join(d, "summary.json"))
    return "ok" if first is not None else "fail"


def cmd_run(a):
    from lffbench import tasks as task_pkg  # noqa: F401  (registers the task modules)
    import importlib
    import pkgutil
    from lffbench.task_base import TASKS
    for m in pkgutil.iter_modules(task_pkg.__path__):
        try:
            importlib.import_module(f"lffbench.tasks.{m.name}")
        except Exception as e:  # a task module still being written elsewhere must not stop the evaluation of the others
            print(f"[vla_eval] skipped task module {m.name}: {type(e).__name__}: {e}", flush=True)
    items = list(a.tasks or [])
    if a.set:
        items += read_set(a.set)
    sessions = parse_items(items)
    i, n = (int(x) for x in a.shard.split("/"))
    sessions = sessions[i::n]
    os.makedirs(a.out, exist_ok=True)
    policy = make_policy(a.policy)
    print(f"[vla_eval] shard {a.shard}: {len(sessions)} sessions, policy {a.policy}, metadata {getattr(policy, 'metadata', None)}", flush=True)
    for task_name, seed in sessions:
        try:
            print(f"[vla_eval] {task_name} s{seed}: {run_one(task_name, seed, a, policy, TASKS)}", flush=True)
        except Exception:  # one broken session must not end the shard; a missing summary.json makes a rerun retry it
            print(f"[vla_eval] {task_name} s{seed}: ERROR\n{traceback.format_exc()}", flush=True)


def wilson(s, n, z=1.96):
    if not n:
        return [None, None]
    p = s / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    m = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [round(float((c - m) / d), 4), round(float((c + m) / d), 4)]


def cmd_report(a):
    rows = []
    for name in sorted(os.listdir(a.dir)):
        p = os.path.join(a.dir, name, "summary.json")
        if os.path.exists(p):
            rows.append(json.load(open(p)))
    if not rows:
        raise SystemExit(f"no finished sessions in {a.dir}")
    k = max(r["k"] for r in rows)

    def stats(group):
        n = len(group)
        at = [sum(1 for r in group if r["first_success"] is not None and r["first_success"] <= j) for j in range(1, k + 1)]
        anyok = sum(1 for r in group if r["first_success_any"] is not None)
        return dict(n=n, succ_at=[round(s / n, 4) for s in at], a1=at[0], ak=at[-1], ak_ci95=wilson(at[-1], n), any_ok=anyok,
                    any_rate=round(anyok / n, 4))

    by_cause, by_task = {}, {}
    for r in rows:
        by_cause.setdefault(str(r.get("cause")), []).append(r)
        by_task.setdefault(r["task"], []).append(r)
    non_l1 = [r for r in rows if r.get("cause") != "L1"]
    report = dict(all=stats(rows), excluding_L1=stats(non_l1) if non_l1 else None,
                  by_cause={c: stats(g) for c, g in sorted(by_cause.items())},
                  by_task={t: stats(g) for t, g in sorted(by_task.items())},
                  ended_by={e: sum(r["ended_by"].count(e) for r in rows) for e in ("budget", "idle", "policy_ended")},
                  infer_s_mean=round(float(np.mean([x for r in rows for x in r["infer_s_mean"] if x is not None] or [0.0])), 4),
                  model_names=sorted({str(r.get("model_name")) for r in rows}),
                  server_code_sha256=sorted({r["server_code_sha256"] for r in rows}))
    json.dump(report, open(os.path.join(a.dir, "report.json"), "w"), indent=1)
    print(f"{'':24s} {'n':>4s} {'A1':>6s} {f'A{k}':>6s} {'any':>6s}")
    print(f"{'all':24s} {report['all']['n']:4d} {report['all']['succ_at'][0]:6.2f} {report['all']['succ_at'][-1]:6.2f} {report['all']['any_rate']:6.2f}")
    if report["excluding_L1"]:
        x = report["excluding_L1"]
        print(f"{'all except L1':24s} {x['n']:4d} {x['succ_at'][0]:6.2f} {x['succ_at'][-1]:6.2f} {x['any_rate']:6.2f}"
              f"   (the paper's Table 1 numbers; A{k} 95% CI {x['ak_ci95']})")
    for c, s in report["by_cause"].items():
        print(f"{c:24s} {s['n']:4d} {s['succ_at'][0]:6.2f} {s['succ_at'][-1]:6.2f} {s['any_rate']:6.2f}")
    for t, s in report["by_task"].items():
        print(f"{t:24s} {s['n']:4d} {s['succ_at'][0]:6.2f} {s['succ_at'][-1]:6.2f} {s['any_rate']:6.2f}")
    print("L1 tasks do not carry the agents' command-level offset for a direct-action policy; see lffbench/vla.py.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--policy", required=True, help="ws://host:port (openpi protocol) or zero")
    r.add_argument("--tasks", nargs="*", help="task:seed[,seed] items")
    r.add_argument("--set", help="file of task:seed[,seed] items, e.g. sets/main_v2_3inst.txt")
    r.add_argument("--out", required=True)
    r.add_argument("--k", type=int, default=3, help="attempts per session")
    r.add_argument("--replan", type=int, default=5, help="actions executed from each chunk (openpi's LIBERO eval: 5)")
    r.add_argument("--res", type=int, default=256, help="camera resolution (the dataset's: 256)")
    r.add_argument("--frame", default="believed", choices=["believed", "true"], help="proprioception frame")
    r.add_argument("--max-steps", type=int, default=None, help="control steps per attempt (default: the agents' budget)")
    r.add_argument("--idle-s", type=float, default=5.0, help="end the attempt after this long without motion (0: off)")
    r.add_argument("--probe-every-s", type=float, default=5.0, help="forked success check every this long (0: off)")
    r.add_argument("--shard", default="0/1", help="i/n: run every n-th session starting at i")
    r.add_argument("--model-name", default=None)
    r.add_argument("--video", action="store_true")
    r.add_argument("--send-step", action="store_true",
                   help='add "lff/attempt_step" to every observation (memory policies: history key + attempt boundary)')
    r.set_defaults(fn=cmd_run)
    p = sub.add_parser("report")
    p.add_argument("dir")
    p.set_defaults(fn=cmd_report)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
