"""Key-renamed copy of an LFF LeRobot v2.1 dataset for FastWAM's loader.

FastWAM (base_lerobot_dataset.py) reads `observation.images.<cam>`, `observation.state`, `action`; the LFF replay
(fine-tuning) dataset uses openpi's LIBERO keys `image`, `wrist_image`, `state`, `actions`. This writes a new dataset dir:
  data/*.parquet       rewritten with renamed columns (values untouched, same row order, same dtypes)
  videos/chunk-*/<new> symlinks to the source per-camera video dirs (no re-encode, no copy)
  meta/info.json, meta/episodes_stats.jsonl   feature keys renamed; episodes.jsonl / tasks.jsonl copied verbatim
The source dir is only read.
usage: python convert_lff_to_fastwam.py <src_dir> <dst_dir>
"""
import json
import shutil
import sys
from pathlib import Path

import pyarrow.parquet as pq

RENAME = {
    "image": "observation.images.image",
    "wrist_image": "observation.images.wrist_image",
    "state": "observation.state",
    "actions": "action",
}


def main(src: Path, dst: Path):
    assert src.is_dir() and not dst.exists(), (src, dst)
    info = json.loads((src / "meta/info.json").read_text())
    assert info["codebase_version"] == "v2.1", info["codebase_version"]
    assert set(RENAME) <= set(info["features"]), info["features"].keys()
    (dst / "meta").mkdir(parents=True)

    info["features"] = {RENAME.get(k, k): v for k, v in info["features"].items()}
    (dst / "meta/info.json").write_text(json.dumps(info, indent=1))
    for name in ("episodes.jsonl", "tasks.jsonl"):
        shutil.copy2(src / "meta" / name, dst / "meta" / name)
    with open(src / "meta/episodes_stats.jsonl") as fin, open(dst / "meta/episodes_stats.jsonl", "w") as fout:
        for line in fin:
            rec = json.loads(line)
            rec["stats"] = {RENAME.get(k, k): v for k, v in rec["stats"].items()}
            fout.write(json.dumps(rec) + "\n")

    n_files = n_rows = 0
    for f in sorted((src / "data").rglob("*.parquet")):
        t = pq.read_table(f)
        t = t.rename_columns([RENAME.get(c, c) for c in t.column_names])
        out = dst / f.relative_to(src)
        out.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(t, out)
        n_files += 1
        n_rows += t.num_rows
    for chunk in sorted((src / "videos").iterdir()):
        for cam in sorted(chunk.iterdir()):
            link = dst / "videos" / chunk.name / RENAME[cam.name]
            link.parent.mkdir(parents=True, exist_ok=True)
            link.symlink_to(cam.resolve(), target_is_directory=True)
    assert n_rows == info["total_frames"], (n_rows, info["total_frames"])
    print(f"wrote {n_files} parquet files, {n_rows} rows -> {dst}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
