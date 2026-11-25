#!/usr/bin/env python
"""Verify the converted LFF set by reading it back through OpenDM's own JsonlDataset + transforms.

For N samples (random + near episode ends + early frames with partial history):
  * state == source parquet state (exact),
  * action chunk (BuildAction, chunk 10, absolute) == source actions[t:t+10], last value repeated past the end (exact),
  * images_1 / images_2 (LoadImages) vs an independent PyAV decode of the SOURCE mp4: MAE / PSNR,
  * history (LoadHistory, 32 slots @ 1 FPS) == source agentview frames t-20k (k=32..1, t-20k >= 0), oldest first,
    count and pixels (MAE / PSNR),
  * prompt == source task string minus one trailing '.', task_index consistent with meta/tasks.jsonl.
Then the full training pipeline (Normalize + ChatTokenization) on a few samples and the token length of every prompt.

OPENDM_ROOT=<patched opendm checkout> LFF_LEROBOT_DATA=<lerobot dataset> LFF_DM05_DATA=<converted dataset> \
  python verify_dm05_dataset.py --n 400 --norm-stats <norm_stats.json>
"""

import argparse
import json
import os
import random
import sys

import av
import numpy as np
import pyarrow.parquet as pq

REPO = os.environ.get("OPENDM_ROOT", ".")  # opendm checkout with lff.patch applied
sys.path.insert(0, REPO)

from opendm.constants.robot import ActionMode  # noqa: E402
from opendm.data.dataset import JsonlDataset  # noqa: E402
from opendm.data.transforms import BuildAction, LoadHistory, LoadImages, Pipeline  # noqa: E402
from opendm.dataset.register import CONVERSATION_DATA  # noqa: E402

SRC = os.environ.get("LFF_LEROBOT_DATA", "")
DST = os.environ.get("LFF_DM05_DATA", "")
CHUNK = 10
SLOTS = 32
FPS = 20

_video_cache = {}


def src_video(ep, cam):
    key = (ep, cam)
    if key not in _video_cache:
        if len(_video_cache) > 8:
            _video_cache.clear()
        frames = {}
        with av.open(f"{SRC}/videos/chunk-000/{cam}/episode_{ep:06d}.mp4") as c:
            s = c.streams.video[0]
            fps, tb = float(s.average_rate), float(s.time_base)
            for f in c.decode(s):
                frames[int(f.pts * tb * fps + 0.5)] = f.to_ndarray(format="rgb24")
        _video_cache[key] = np.stack([frames[i] for i in range(len(frames))])
    return _video_cache[key]


def psnr(mse):
    return float("inf") if mse == 0 else 10 * np.log10(255.0**2 / mse)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--norm-stats", default=None)
    ap.add_argument("--out", default=os.path.join(DST or ".", "dm05", "verify_report.json"))
    a = ap.parse_args()
    if not SRC or not DST:
        sys.exit("set LFF_LEROBOT_DATA (source LeRobot dataset) and LFF_DM05_DATA (converted dataset)")
    random.seed(a.seed)

    info = CONVERSATION_DATA["lff_v15_34tasks"]
    meta = {k: (v.value if hasattr(v, "value") else v) for k, v in info.items()
            if k not in ("jsonl_dir", "image_dir", "image_keys", "image_prompts")}
    pipe = Pipeline([
        BuildAction(action_horizon=CHUNK, action_mode=ActionMode.ABSOLUTE),
        LoadImages(image_keys=info["image_keys"], image_dir=info["image_dir"]),
        LoadHistory(image_key=info["image_keys"][0], image_dir=info["image_dir"], max_history_images=SLOTS),
    ])
    ds = JsonlDataset(jsonl_dir=info["jsonl_dir"], transforms=pipe, dataset_name="lff_v15_34tasks",
                      dataset_meta=meta)
    tasks = {json.loads(l)["task_index"]: json.loads(l)["task"] for l in open(f"{SRC}/meta/tasks.jsonl")}
    ep_task = {json.loads(l)["episode_index"]: json.loads(l)["tasks"][0] for l in open(f"{SRC}/meta/episodes.jsonl")}
    ep_len = {json.loads(l)["episode_index"]: json.loads(l)["length"] for l in open(f"{SRC}/meta/episodes.jsonl")}
    assert len(ds) == sum(ep_len.values()) - len(ep_len), (len(ds), sum(ep_len.values()))  # drop_last_frame

    # sample indices: random, near episode ends (chunk padding), early frames (partial history)
    by_ep = {}
    for i, (fid, fr) in enumerate(ds.sample_index):
        by_ep.setdefault(fid, []).append(i)
    n_rand, n_end, n_early = int(a.n * 0.6), int(a.n * 0.25), a.n - int(a.n * 0.6) - int(a.n * 0.25)
    idxs = random.sample(range(len(ds)), n_rand)
    fids = list(by_ep)
    idxs += [random.choice(by_ep[f][-CHUNK:]) for f in random.choices(fids, k=n_end)]
    idxs += [random.choice(by_ep[f][: SLOTS * FPS]) for f in random.choices(fids, k=n_early)]
    random.shuffle(idxs)

    stats = dict(n=0, state_max_abs=0.0, action_max_abs=0.0, n_padded_chunks=0, hist_count_mismatch=0,
                 prompt_mismatch=0, task_index_mismatch=0)
    cur_mae, cur_mse, hist_mae, hist_mse = {1: [], 2: []}, {1: [], 2: []}, [], []
    n_hist_imgs = []
    parquet_cache = {}
    for k, idx in enumerate(idxs):
        s = ds[idx]
        fid, t = ds.sample_index[idx]
        jf = ds.id_to_jsonl[fid]
        ep = int(os.path.basename(jf)[len("episode_"):-len(".jsonl")])
        if ep not in parquet_cache:
            if len(parquet_cache) > 16:
                parquet_cache.clear()
            parquet_cache[ep] = pq.read_table(f"{SRC}/data/chunk-000/episode_{ep:06d}.parquet").to_pandas()
        df = parquet_cache[ep]
        n = len(df)
        st = np.asarray(df["state"].iloc[t], np.float32)
        stats["state_max_abs"] = max(stats["state_max_abs"], float(np.abs(s["state"] - st).max()))
        acts = np.stack([np.asarray(df["actions"].iloc[min(t + j, n - 1)], np.float32) for j in range(CHUNK)])
        stats["n_padded_chunks"] += int(t + CHUNK - 1 > n - 1)
        assert s["action"].shape == (1, CHUNK, 7), s["action"].shape
        stats["action_max_abs"] = max(stats["action_max_abs"], float(np.abs(s["action"][0] - acts).max()))
        want_prompt = ep_task[ep].strip()
        want_prompt = want_prompt[:-1] if want_prompt.endswith(".") else want_prompt
        stats["prompt_mismatch"] += int(s["prompt"] != want_prompt)
        stats["task_index_mismatch"] += int(tasks[int(df["task_index"].iloc[t])] != ep_task[ep]
                                            or s["task_index"] != int(df["task_index"].iloc[t]))
        for ci, cam in ((1, "image"), (2, "wrist_image")):
            ref = src_video(ep, cam)[t].astype(np.float64)
            got = np.asarray(s["images"][ci - 1], np.float64)
            assert got.shape == ref.shape, (got.shape, ref.shape)
            cur_mae[ci].append(np.abs(got - ref).mean())
            cur_mse[ci].append(((got - ref) ** 2).mean())
        want_hist = [t - FPS * j for j in range(SLOTS, 0, -1) if t - FPS * j >= 0]
        n_hist_imgs.append(len(s["history_images"]))
        if len(want_hist) != len(s["history_images"]):
            stats["hist_count_mismatch"] += 1
        else:
            vid = src_video(ep, "image")
            for fr, img in zip(want_hist, s["history_images"], strict=True):
                ref = vid[fr].astype(np.float64)
                got = np.asarray(img, np.float64)
                hist_mae.append(np.abs(got - ref).mean())
                hist_mse.append(((got - ref) ** 2).mean())
        stats["n"] += 1
        if (k + 1) % 50 == 0:
            print(f"{k + 1}/{len(idxs)} checked", flush=True)

    def agg(mae, mse):
        mae, mse = np.asarray(mae), np.asarray(mse)
        return dict(n_images=int(mae.size), mae_mean=float(mae.mean()), mae_max=float(mae.max()),
                    psnr_mean_db=float(np.mean([psnr(m) for m in mse])), psnr_min_db=float(psnr(mse.max())))

    report = dict(
        dataset=DST, source=SRC, registered="lff_v15_34tasks", n_samples_in_dataset=len(ds),
        checks=stats, chunk=CHUNK, history_slots=SLOTS, fps=FPS,
        images_1_agentview=agg(cur_mae[1], cur_mse[1]), images_2_wrist=agg(cur_mae[2], cur_mse[2]),
        history_agentview=agg(hist_mae, hist_mse),
        history_images_per_sample=dict(mean=float(np.mean(n_hist_imgs)), min=int(np.min(n_hist_imgs)),
                                       full32_frac=float(np.mean(np.asarray(n_hist_imgs) == SLOTS))),
    )

    # Full training pipeline on a few samples + token length of every prompt (history pads make it prompt-only).
    if a.norm_stats:
        from transformers import AutoProcessor

        sys.path.insert(0, f"{REPO}/playground")
        import dm05_mem_lff as P

        dc = P.DM05DataConfig(norm_stats_root=os.path.dirname(a.norm_stats))
        assert str(dc.norm_stats_path(CHUNK)) == a.norm_stats, dc.norm_stats_path(CHUNK)
        proc = AutoProcessor.from_pretrained(P.DEFAULT_CKPT)
        tds, coll = dc.build_dataset(proc, CHUNK, P.MODEL_MAX_LENGTH)
        lens = {}
        first_by_task = {}
        for f, idxl in by_ep.items():
            line = json.loads(open(ds.id_to_jsonl[f]).readline())
            first_by_task.setdefault(line["task_index"], idxl[-1])  # a late frame -> full 32-slot history
        for ti, idx in sorted(first_by_task.items()):
            out = tds[idx]
            lens[ti] = int(out["input_ids"].shape[1])
            assert int(out["history_mask"].sum()) == 16 * int(out["history_pixel_values"].shape[0])
        batch = coll([tds[i] for i in idxs[:4]])
        report["training_pipeline"] = dict(
            model_max_length=P.MODEL_MAX_LENGTH, prompt_token_len_by_task_index=lens,
            prompt_token_len_max=max(lens.values()), prompt_token_len_min=min(lens.values()),
            batch_shapes={k: list(v.shape) for k, v in batch.items() if hasattr(v, "shape")},
            action_norm_range=[float(batch["action"][..., :7].min()), float(batch["action"][..., :7].max())],
        )
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(report, f, indent=1)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
