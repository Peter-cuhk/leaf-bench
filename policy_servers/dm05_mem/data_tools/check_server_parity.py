"""Parity of the LFF eval server's inputs with the training data path.

For random training frames (episode, t): the server path builds images from the source AV1 frames (JPEG round trip),
history from t-20k, prompt stripped of one ".", and the training path is OpenDM's JsonlDataset + LoadImages/LoadHistory
on the converted dataset (what training read). Compares raw images, history images, prompt, then the processed model
inputs (OpenDM inference input_transform on both) tensor by tensor.

  OPENDM_ROOT=<patched opendm checkout> LFF_LEROBOT_DATA=<lerobot dataset> LFF_DM05_DATA=<converted dataset> \
    python check_server_parity.py --ckpt <ckpt dir> [--n 24]
"""
import argparse, json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
import verify_dm05_dataset as V  # noqa: E402  (sets sys.path to OPENDM_ROOT, constants, src_video)
sys.path.insert(0, os.path.join(V.REPO, "playground"))
import lff_policy_server as S  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--out", default="server_parity.json")
    a = ap.parse_args()
    random.seed(1)
    info = V.CONVERSATION_DATA["lff_v15_34tasks"]
    meta = {k: (v.value if hasattr(v, "value") else v) for k, v in info.items()
            if k not in ("jsonl_dir", "image_dir", "image_keys", "image_prompts")}
    pipe = V.Pipeline([V.LoadImages(image_keys=info["image_keys"], image_dir=info["image_dir"]),
                       V.LoadHistory(image_key=info["image_keys"][0], image_dir=info["image_dir"], max_history_images=V.SLOTS)])
    ds = V.JsonlDataset(jsonl_dir=info["jsonl_dir"], transforms=pipe, dataset_name="lff_v15_34tasks", dataset_meta=meta)
    ep_task = {json.loads(l)["episode_index"]: json.loads(l)["tasks"][0] for l in open(f"{V.SRC}/meta/episodes.jsonl")}
    exp = S.build_inference(a.ckpt, [])
    ic = exp.inference_config
    res = dict(n=0, img_max_abs=0, hist_max_abs=0, hist_count_mismatch=0, prompt_mismatch=0, tensor_max_abs={}, tensor_shape_mismatch=0)
    idxs = random.sample(range(len(ds)), a.n // 2)
    by_ep = {}
    for i, (fid, fr) in enumerate(ds.sample_index):
        by_ep.setdefault(fid, []).append(i)
    idxs += [random.choice(by_ep[f][: V.SLOTS * V.FPS]) for f in random.choices(list(by_ep), k=a.n - len(idxs))]
    for idx in idxs:
        s = ds[idx]
        fid, t = ds.sample_index[idx]
        ep = int(os.path.basename(ds.id_to_jsonl[fid])[len("episode_"):-len(".jsonl")])
        vid_a, vid_w = V.src_video(ep, "image"), V.src_video(ep, "wrist_image")
        cur = [S.jpeg_roundtrip(vid_a[t]), S.jpeg_roundtrip(vid_w[t])]
        hist = [S.jpeg_roundtrip(vid_a[k]) for k in S.history_steps(t, V.SLOTS)]
        prompt = S.strip_prompt(ep_task[ep])
        res["prompt_mismatch"] += int(prompt != s["prompt"])
        res["img_max_abs"] = max(res["img_max_abs"], *[int(np.abs(np.asarray(x, int) - np.asarray(y, int)).max()) for x, y in zip(cur, s["images"])])
        if len(hist) != len(s["history_images"]):
            res["hist_count_mismatch"] += 1
        elif hist:
            res["hist_max_abs"] = max(res["hist_max_abs"], *[int(np.abs(np.asarray(x, int) - np.asarray(y, int)).max()) for x, y in zip(hist, s["history_images"])])
        state = np.zeros(8, np.float32).tolist()
        d_srv = ic._prepare_model_input(text=prompt, images=cur, states=state, robot_type="Franka", history_images=hist)
        d_trn = ic._prepare_model_input(text=s["prompt"], images=list(s["images"]), states=state, robot_type="Franka",
                                        history_images=list(s["history_images"]))
        m_srv, m_trn = ic.input_transform(d_srv), ic.input_transform(d_trn)
        for k in m_srv:
            if isinstance(m_srv[k], torch.Tensor):
                if m_srv[k].shape != m_trn[k].shape:
                    res["tensor_shape_mismatch"] += 1
                    continue
                diff = float((m_srv[k].float() - m_trn[k].float()).abs().max()) if m_srv[k].numel() else 0.0
                res["tensor_max_abs"][k] = max(res["tensor_max_abs"].get(k, 0.0), diff)
        res["n"] += 1
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
