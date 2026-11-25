#!/usr/bin/env python
"""Convert the LFF Bench replay training set (LeRobot v2.1) to OpenDM JSONL + JPEG frames.

Source (read only): $LFF_LEROBOT_DATA  (meta/{tasks,episodes}.jsonl, data/chunk-000/*.parquet,
                    videos/chunk-000/{image,wrist_image}/*.mp4)
Output:             $LFF_DM05_DATA     (the root that opendm/dataset/lff.py registers)
  jsonl/episode_XXXXXX.jsonl        one line per frame (OpenDM frame format, explicit `action`)
  images/episode_XXXXXX/{image,wrist_image}/NNNNNN.jpg   256x256, upright, JPEG q95 (4:4:4)
  jsonl/index_cache.json            OpenDM index (absolute jsonl paths -> n frames), written last

Values are copied exactly (float32 -> JSON double repr, exact round trip). Gripper stays LFF native
(-1 open / +1 close, same as LIBERO). Images are not rotated (LFF cameras are upright).
Prompt: the episode's task string with one trailing '.' removed, because OpenDM's ChatTokenization
renders "Task: {prompt}.\n" (an eval server must apply the same rule).

Run in the OpenDM environment:
  LFF_LEROBOT_DATA=<lerobot dataset> LFF_DM05_DATA=<output dir> python convert_lff_to_dm05.py --workers 8
"""

import argparse
import io
import json
import os
import sys
import time
from multiprocessing import Pool

import av
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

SRC = os.environ.get("LFF_LEROBOT_DATA", "")
DST = os.environ.get("LFF_DM05_DATA", "")
CAMS = ("image", "wrist_image")  # -> images_1 (main view, history source), images_2
JPEG_KW = dict(quality=95, subsampling=0, optimize=False)


def prompt_for_model(task: str) -> str:
    task = task.strip()
    return task[:-1] if task.endswith(".") else task


def decode_video(path: str, n_expected: int) -> np.ndarray:
    frames = {}
    with av.open(path) as c:
        s = c.streams.video[0]
        fps = float(s.average_rate)
        tb = float(s.time_base)
        for f in c.decode(s):
            idx = int(f.pts * tb * fps + 0.5)
            frames[idx] = f.to_ndarray(format="rgb24")
    if sorted(frames) != list(range(n_expected)):
        raise RuntimeError(f"{path}: decoded indices {len(frames)} != expected {n_expected}")
    return np.stack([frames[i] for i in range(n_expected)])


def convert_episode(args):
    ep, task, overwrite = args
    name = f"episode_{ep:06d}"
    jsonl_path = os.path.join(DST, "jsonl", f"{name}.jsonl")
    if os.path.exists(jsonl_path) and not overwrite:
        with open(jsonl_path) as f:
            return ep, sum(1 for _ in f), 0, "skip"
    df = pq.read_table(os.path.join(SRC, "data", "chunk-000", f"{name}.parquet")).to_pandas()
    n = len(df)
    assert (df["frame_index"].to_numpy() == np.arange(n)).all(), name
    assert (df["episode_index"].to_numpy() == ep).all(), name
    nbytes = 0
    for cam in CAMS:
        vid = decode_video(os.path.join(SRC, "videos", "chunk-000", cam, f"{name}.mp4"), n)
        assert vid.shape[1:] == (256, 256, 3), vid.shape
        out_dir = os.path.join(DST, "images", name, cam)
        os.makedirs(out_dir, exist_ok=True)
        for i in range(n):
            buf = io.BytesIO()
            Image.fromarray(vid[i]).save(buf, format="JPEG", **JPEG_KW)
            data = buf.getvalue()
            nbytes += len(data)
            with open(os.path.join(out_dir, f"{i:06d}.jpg"), "wb") as f:
                f.write(data)
    prompt = prompt_for_model(task)
    lines = []
    for i in range(n):
        row = df.iloc[i]
        rec = {
            "images_1": {"type": "image", "url": f"{name}/image/{i:06d}.jpg"},
            "images_2": {"type": "image", "url": f"{name}/wrist_image/{i:06d}.jpg"},
            "state": [float(x) for x in np.asarray(row["state"], dtype=np.float32)],
            "action": [float(x) for x in np.asarray(row["actions"], dtype=np.float32)],
            "prompt": prompt,
            "is_robot": True,
            "episode_index": ep,
            "frame_index": i,
            "task_index": int(row["task_index"]),
        }
        lines.append(json.dumps(rec, separators=(",", ":")))
    tmp = jsonl_path + ".tmp"
    with open(tmp, "w") as f:
        f.write("\n".join(lines) + "\n")
    os.replace(tmp, jsonl_path)  # jsonl appears only after all its images exist
    return ep, n, nbytes, "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    if not SRC or not DST:
        sys.exit("set LFF_LEROBOT_DATA (source LeRobot dataset) and LFF_DM05_DATA (output dir)")
    os.makedirs(os.path.join(DST, "jsonl"), exist_ok=True)
    os.makedirs(os.path.join(DST, "images"), exist_ok=True)
    tasks = {}
    for line in open(os.path.join(SRC, "meta", "tasks.jsonl")):
        r = json.loads(line)
        tasks[r["task_index"]] = r["task"]
    eps = [json.loads(l) for l in open(os.path.join(SRC, "meta", "episodes.jsonl"))]
    if a.limit:
        eps = eps[: a.limit]
    jobs = []
    for e in eps:
        assert len(e["tasks"]) == 1, e
        jobs.append((e["episode_index"], e["tasks"][0], a.overwrite))
    t0 = time.time()
    done, frames, nbytes = 0, 0, 0
    results = {}
    with Pool(a.workers) as pool:
        for ep, n, b, st in pool.imap_unordered(convert_episode, jobs):
            results[ep] = n
            done += 1
            frames += n
            nbytes += b
            if done % 20 == 0 or done == len(jobs):
                el = time.time() - t0
                print(f"[{el:7.0f}s] {done}/{len(jobs)} eps, {frames} frames, {nbytes/1e9:.2f} GB new jpeg",
                      flush=True)
    expected = {e["episode_index"]: e["length"] for e in eps}
    bad = {k: (results.get(k), v) for k, v in expected.items() if results.get(k) != v}
    if bad:
        print("LENGTH MISMATCH", bad)
        sys.exit(1)
    if a.limit is None:
        index = {"data": {os.path.join(DST, "jsonl", f"episode_{ep:06d}.jsonl"): expected[ep]
                          for ep in sorted(expected)}}
        with open(os.path.join(DST, "jsonl", "index_cache.json"), "w") as f:
            json.dump(index, f, indent=2)
        print("index_cache.json written:", len(index["data"]), "episodes", sum(index["data"].values()), "frames")


if __name__ == "__main__":
    main()
