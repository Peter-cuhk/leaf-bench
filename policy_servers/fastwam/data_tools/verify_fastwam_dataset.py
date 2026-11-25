"""Verify the key-renamed LFF dataset through FastWAM's own loader against the untouched source.

Reads samples with fastwam.datasets.lerobot.base_lerobot_dataset.BaseLerobotDataset using the training window
(obs_size = num_frames = 33 -> 33 state/image frames, 32 actions) and compares, per sampled index:
  state [33, 8] and action [32, 7]  vs the SOURCE parquet (`state`, `actions`), clamped at the episode end;
  both cameras [33, 3, 256, 256]     vs an independent PyAV decode of the SOURCE mp4 (all frames, by frame_index);
  *_is_pad                           vs (frame + k >= episode length).
usage (PYTHONPATH=policy/FastWAM/FastWAM/src): python verify_fastwam_dataset.py <src_dir> <dst_dir> <out_json> [n_random] [n_tail]
"""
import json
import sys
import time
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq
import torch

from fastwam.datasets.lerobot.base_lerobot_dataset import BaseLerobotDataset

src, dst, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
n_random = int(sys.argv[4]) if len(sys.argv) > 4 else 150
n_tail = int(sys.argv[5]) if len(sys.argv) > 5 else 50
T = 33
shape_meta = {
    "images": [{"key": "image", "raw_shape": [3, 256, 256], "shape": [3, 224, 224]},
               {"key": "wrist_image", "raw_shape": [3, 256, 256], "shape": [3, 224, 224]}],
    "action": [{"key": "default", "raw_shape": 7, "shape": 7}],
    "state": [{"key": "default", "raw_shape": 8, "shape": 8}],
}
ds = BaseLerobotDataset([str(dst)], shape_meta=shape_meta, obs_size=T, action_size=T - 1,
                        val_set_proportion=0.0, is_training_set=True)
ds._set_return_images(True)
info = json.loads((src / "meta/info.json").read_text())
assert len(ds) == info["total_frames"], (len(ds), info["total_frames"])
ep_from = ds.episode_data_index["from"].numpy()
ep_to = ds.episode_data_index["to"].numpy()

rng = np.random.default_rng(0)
idx = list(rng.choice(len(ds), n_random, replace=False))
tail_eps = rng.choice(len(ep_from), n_tail, replace=False)
idx += [int(ep_to[e] - 1 - rng.integers(0, T)) for e in tail_eps]  # windows that run past the episode end

_vid_cache = {}
def decode_all(path):
    if path not in _vid_cache:
        if len(_vid_cache) > 8:
            _vid_cache.clear()
        with av.open(str(path)) as c:
            _vid_cache[path] = np.stack([f.to_ndarray(format="rgb24") for f in c.decode(video=0)])
    return _vid_cache[path]

res = {"n_samples": len(idx), "state_max_abs_err": 0.0, "action_max_abs_err": 0.0, "pad_mismatch": 0,
       "image_exact_frac": {}, "image_max_abs_err": {}, "image_mean_abs_err": {}, "task_mismatch": 0,
       "n_padded_windows": 0}
img_exact = {"image": [], "wrist_image": []}
img_max = {"image": 0, "wrist_image": 0}
img_mae = {"image": [], "wrist_image": []}
tasks = [json.loads(l) for l in open(src / "meta/tasks.jsonl")]
tasks = {t["task_index"]: t["task"] for t in tasks}
t0 = time.time()
for i in idx:
    i = int(i)
    s = ds[i]
    ep = int(np.searchsorted(ep_to, i, side="right"))
    assert ep_from[ep] <= i < ep_to[ep]
    f = i - ep_from[ep]
    L = ep_to[ep] - ep_from[ep]
    tab = pq.read_table(src / f"data/chunk-000/episode_{ep:06d}.parquet").to_pydict()
    assert len(tab["state"]) == L and tab["frame_index"][f] == f
    k = np.arange(T)
    cl = np.minimum(f + k, L - 1)
    st = np.asarray(tab["state"], dtype=np.float32)[cl]
    ac = np.asarray(tab["actions"], dtype=np.float32)[cl[: T - 1]]
    res["state_max_abs_err"] = max(res["state_max_abs_err"], float(np.abs(s["state"]["default"].numpy() - st).max()))
    res["action_max_abs_err"] = max(res["action_max_abs_err"], float(np.abs(s["action"]["default"].numpy() - ac).max()))
    pad = (f + k) >= L
    res["n_padded_windows"] += int(pad.any())
    res["pad_mismatch"] += int((s["state_is_pad"].numpy() != pad).any()) + int((s["image_is_pad"].numpy() != pad).any()) \
        + int((s["action_is_pad"].numpy() != pad[: T - 1]).any())
    res["task_mismatch"] += int(s["task"] != tasks[tab["task_index"][f]])
    for cam in ("image", "wrist_image"):
        ref = decode_all(src / f"videos/chunk-000/{cam}/episode_{ep:06d}.mp4")
        assert len(ref) == L, (cam, ep, len(ref), L)
        ref = torch.from_numpy(ref[cl]).permute(0, 3, 1, 2).int()
        got = s["images"][cam].int()
        assert got.shape == ref.shape, (got.shape, ref.shape)
        d = (got - ref).abs()
        img_exact[cam].append(float((d == 0).float().mean()))
        img_max[cam] = max(img_max[cam], int(d.max()))
        img_mae[cam].append(float(d.float().mean()))
for cam in img_exact:
    res["image_exact_frac"][cam] = float(np.mean(img_exact[cam]))
    res["image_max_abs_err"][cam] = img_max[cam]
    res["image_mean_abs_err"][cam] = float(np.mean(img_mae[cam]))
res["seconds"] = round(time.time() - t0, 1)
res["src"], res["dst"] = str(src), str(dst)
res["ok"] = (res["state_max_abs_err"] == 0 and res["action_max_abs_err"] == 0 and res["pad_mismatch"] == 0
             and res["task_mismatch"] == 0 and all(v <= 1 for v in img_max.values()))
out.write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
