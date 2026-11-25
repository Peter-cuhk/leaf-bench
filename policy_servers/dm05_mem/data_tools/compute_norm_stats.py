#!/usr/bin/env python
"""Precompute OpenDM normalization stats for dm05_mem_lff (so no rank computes them at job start).

Uses OpenDM's own DM05DataConfig.compute_norm_stats (same data stream as training: BuildAction(chunk, absolute)
over every sample, q01/q99/mean/std of state and of all chunk actions) and stores the result as
<out_dir>/norm_stats.json, which DM05DataConfig.norm_stats_path() picks up first when
--data-config.norm-stats-root <out_dir> is passed.

OPENDM_ROOT=<patched opendm checkout> LFF_DM05_DATA=<converted dataset> \
  python compute_norm_stats.py --out-dir <dir> [--chunk 10] [--jsonl-dir <subset>] [--workers 8]
"""

import argparse
import hashlib
import json
import os
import pathlib
import shutil
import sys

REPO = os.environ.get("OPENDM_ROOT", ".")  # opendm checkout with lff.patch applied
sys.path.insert(0, REPO)
sys.path.insert(0, f"{REPO}/playground")

import dm05_mem_lff as P  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--chunk", type=int, default=10)
    ap.add_argument("--jsonl-dir", default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=128)
    a = ap.parse_args()
    out = pathlib.Path(a.out_dir)
    final = out / "norm_stats.json"
    if final.exists():
        sys.exit(f"{final} exists; refusing to overwrite")
    out.mkdir(parents=True, exist_ok=True)
    dc = P.DM05DataConfig(norm_stats_root=str(out), jsonl_dir=a.jsonl_dir)
    digest_path = dc.norm_stats_path(a.chunk)
    dc.compute_norm_stats(action_horizon=a.chunk, batch_size=a.batch_size, num_workers=a.workers)
    shutil.move(str(digest_path), str(final))
    stats = json.loads(final.read_text())
    meta = dict(dataset_name=dc.dataset_name, jsonl_dir=dc._dataset_info()["jsonl_dir"], chunk=a.chunk,
                action_transform=str(dc._action_transform(a.chunk)), upstream_digest_name=digest_path.name,
                sha256=hashlib.sha256(final.read_bytes()).hexdigest())
    (out / "norm_stats.meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))
    print(json.dumps(stats, indent=1)[:3000])


if __name__ == "__main__":
    main()
