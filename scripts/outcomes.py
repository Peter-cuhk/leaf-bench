"""Per-instance outcomes of api_batch.py batches, in the paper's terms (the history gain needs --memfree followup):

  CS  attempt 1 succeeded with no error event in it        IR  attempt 1 succeeded after an error event (repaired
  XR  attempt 1 failed, a later attempt succeeded              within the attempt)
  F   no attempt succeeded                                   S?  attempt 1 succeeded, but the task logs no error events
                                                                 (CS or IR cannot be told apart automatically)
  A@1 = CS + IR (+ S?), A@3 = A@1 + XR (history condition, k = 3); pass@k = the memory-free chain (attempt 1 shared
  with the history run, then fresh agents) succeeded; history gain = A@3 - pass@k, paired per instance, over the
  instances whose scene resets between attempts (tasks with protocol "within" have no memory-free chain).

  python scripts/outcomes.py --batch main_opus [--batch ...] [--json out.json]

An error event is read from the task's outcome dict of the successful attempt: trap_fired / recovered_in_attempt
true, or one of the n_* counters of mistakes (n_bad_pushes, n_wrong_way, n_regressions, n_load_falls, ...) above 0.
A@1, A@3, XR, F and the history gain are computed exactly as in the paper. The classification is fully automatic;
S? cases (and any other label) can be reviewed by hand from the run's logs (trajectory.jsonl, events.jsonl, the
agent transcript, the optional video).
The finish reason of every failed attempt is printed so that false success claims can be judged (not judged here).
"""
import argparse
import ast
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import api_batch  # noqa: E402

ERROR_FLAGS = ("trap_fired", "recovered_in_attempt")
ERROR_COUNTS = ("n_bad_pushes", "n_turned_pushes", "n_wrong_way", "n_regressions", "n_load_falls", "n_trap_events",
                "n_missed_strikes", "n_open_gripper_pushes")


def attempts(log):
    """[(attempt, success, outcome dict, finish reason)] from the robot server log."""
    out = []
    p = os.path.join(log or "", "events.jsonl")
    if not os.path.exists(p):
        return out
    for line in open(p):
        e = json.loads(line)
        if e.get("ev") != "done":
            continue
        o = e.get("outcome") or {}
        if isinstance(o, str):
            try:
                o = ast.literal_eval(o)
            except (ValueError, SyntaxError):
                o = {}
        out.append((int(e["attempt"]), e["success"] in (True, "True"), o, e.get("reason") or ""))
    return sorted(out, key=lambda x: x[0])


def error_event(o):
    """True / False if the outcome dict says whether an error happened, None if the task logs no error events."""
    keys = [k for k in ERROR_FLAGS + ERROR_COUNTS if k in o]
    if not keys:
        return None
    return any(bool(o[k]) for k in ERROR_FLAGS if k in o) or any((o.get(k) or 0) > 0 for k in ERROR_COUNTS if k in o)


def instance_rows(m, batch=None):
    rows = []
    for r in m["runs"]:
        if r["cond"] != "harness" or r["status"] != "done":
            continue
        att = attempts(r.get("log"))
        if not att:
            continue
        hist = "".join("S" if s else "F" for _, s, _, _ in att)
        if att[0][1]:
            ev = error_event(att[0][2])
            cls = "S?" if ev is None else ("IR" if ev else "CS")
        else:
            cls = "XR" if any(s for _, s, _, _ in att) else "F"
        within = api_batch.episode_protocol(r.get("log")) == "within"
        chain = sorted((x for x in m["runs"] if x.get("chain") == r["id"]), key=lambda x: x["rep"])
        mf = None
        if not within and r.get("followup"):  # batches without --memfree followup have no memory-free chain
            mf = hist[0] + "".join("S" if any(api_batch.attempt_results(x.get("log"))) else
                                   ("F" if x["status"] == "done" else "?") for x in chain)
        failed = [(a, reason) for a, s, _, reason in att if not s]
        failed += [(f"mf{x['rep'] + 1}", rr) for x in chain for _, s, _, rr in attempts(x.get("log")) if not s]
        rows.append(dict(task=r["task"], seed=r["seed"], cls=cls, batch=batch, run_id=r["id"],
                         history=hist, memfree=mf, within=within,
                         a1=att[0][1], a3=any(s for _, s, _, _ in att),
                         passk=None if mf is None else ("S" in mf), failed_reasons=failed))
    return rows


def summary(rows):
    n = len(rows)
    paired = [x for x in rows if x["passk"] is not None and "?" not in (x["memfree"] or "")]
    cnt = {c: sum(1 for x in rows if x["cls"] == c) for c in ("CS", "IR", "S?", "XR", "F")}
    return dict(n=n, **cnt, A1=sum(x["a1"] for x in rows), A3=sum(x["a3"] for x in rows), n_paired=len(paired),
                A3_paired=sum(x["a3"] for x in paired), passk_paired=sum(x["passk"] for x in paired),
                delta_paired=(sum(x["a3"] for x in paired) - sum(x["passk"] for x in paired)) / max(1, len(paired)))


def wilson(k, n, z=1.96):
    """95% Wilson score interval of k successes in n, in %."""
    if not n:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return (100 * (c - h), 100 * (c + h))


def print_paper_row(s):
    """One line in the format of the paper's main table (percent of instances)."""
    n = max(1, s["n"])
    pct = lambda k: f"{100 * k / n:.1f}"
    lo1, hi1 = wilson(s["A1"], s["n"])
    lo3, hi3 = wilson(s["A3"], s["n"])
    print("| n | CS % | IR % | S? % | XR % | F % | A@1 % [95% CI] | A@3 % [95% CI] | history gain (points, paired n) |")
    print("|---|---|---|---|---|---|---|---|---|")
    print(f"| {s['n']} | {pct(s['CS'])} | {pct(s['IR'])} | {pct(s['S?'])} | {pct(s['XR'])} | {pct(s['F'])} | "
          f"{pct(s['A1'])} [{lo1:.0f}, {hi1:.0f}] | {pct(s['A3'])} [{lo3:.0f}, {hi3:.0f}] | "
          f"{100 * s['delta_paired']:+.1f} (n={s['n_paired']}) |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", action="append", required=True)
    ap.add_argument("--json", default=None)
    ap.add_argument("--runs-root", help="read manifests from another checkout's runs/api directory")
    a = ap.parse_args()
    if a.runs_root:
        api_batch.RUNS = os.path.abspath(a.runs_root)
    rows = []
    for b in a.batch:
        rows += instance_rows(api_batch.load(b), batch=b)
    print("CS / IR: automatic task-counter classification (S? = no error events logged by the task)")
    print("| task | seed | outcome | history | memory-free | note |\n|---|---|---|---|---|---|")
    for x in rows:
        print(f"| {x['task']} | {x['seed']} | {x['cls']} | {x['history']} | {x['memfree'] or '—'} | "
              f"{'scene persists: no memory-free chain' if x['within'] else ''} |")
    s = summary(rows)
    print()
    print_paper_row(s)
    print(f"\nn={s['n']}  CS={s['CS']} IR={s['IR']} S?={s['S?']} XR={s['XR']} F={s['F']}  A1={s['A1']}/{s['n']}  "
          f"A3={s['A3']}/{s['n']}  paired (no persisting scene, chain finished): n={s['n_paired']} "
          f"A3={s['A3_paired']} pass@k={s['passk_paired']} delta={s['delta_paired']:+.3f}")
    print("\nfinish reasons of failed attempts (for judging false success claims):")
    for x in rows:
        for att, reason in x["failed_reasons"]:
            print(f"  {x['task']} {att}: {reason[:160]}")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(dict(rows=rows, summary=s), f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
