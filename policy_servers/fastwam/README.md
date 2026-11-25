# FastWAM reference adapter (fine-tuning and serving)

This directory contains the changes we made to FastWAM to fine-tune it on the benchmark's replay data and serve it to
the VLA evaluator (`scripts/vla_eval.py`, Section 6 of the top-level README). It ships as a patch against the public
upstream code, not as a copy of it.

| | |
|---|---|
| Upstream repository | https://github.com/XPolicyLab/XPolicyLab |
| Commit | `5d0be1499634d3176258c8f2e31f5fe816497b0a` |
| Subdirectory | `policy/FastWAM/FastWAM` (FastWAM itself) |
| Licenses | XPolicyLab: Apache-2.0; `policy/FastWAM/FastWAM` carries its own MIT license (The FastWAM Authors). The patch is released under the same terms as the files it modifies. |

## Files

- `lff.patch`: `git diff` relative to the XPolicyLab repository root.
- `data_tools/`: scripts that turn the benchmark's LeRobot replay dataset into FastWAM's training input.

### What the patch changes (all under `policy/FastWAM/FastWAM/`)

| File | Change |
|---|---|
| `configs/data/lff_2cam.yaml` (new) | Data config: `libero_2cam.yaml` with the LFF dataset, 256 px raw images, LFF text cache and norm-stats path (set by environment variables, see below). |
| `configs/task/lff_uncond_2cam224_1e-4.yaml` (new) | Task config: `libero_uncond_2cam224_1e-4.yaml` with the LFF data config, 16 per device, lr 1e-4 cosine, raw Wan2.2 `.pth` files, ActionDiT path, keep only the newest full training state. |
| `configs/train.yaml` | Adds `freeze_video_expert: false` and `keep_last_n_states: null` (defaults = upstream behavior). |
| `src/fastwam/trainer.py` | Optional `freeze_video_expert` (single-device smoke tests only) and `keep_last_n_states` (prune old DeepSpeed state dirs); optimizer only gets `requires_grad` params (no-op when nothing is frozen); a weights-only `resume=<.pt>` is loaded before `accelerator.prepare` (upstream loaded it after, so DeepSpeed ZeRO silently restored the pre-load weights; this fix does not affect the paper's run, which starts from Wan2.2 / ActionDiT). |
| `src/fastwam/datasets/lerobot/lerobot/datasets/video_utils.py` | PyAV-only frame decoder used when torchcodec is unavailable or `backend="pyav"` (some torchvision builds lack `VideoReader`); same nearest-frame/tolerance logic. |
| `experiments/lff/__init__.py` (new) | Package marker. |
| `experiments/lff/preprocess.py` (new) | Observation -> model inputs using the training transforms exactly (images, state normalization, prompt cache), and action denormalization. |
| `experiments/lff/policy_server.py` (new) | openpi-websocket policy server for `vla_eval.py`: returns `{"actions": (32, 7)}` in the benchmark's convention. |
| `experiments/lff/check_preprocess_parity.py` (new) | Offline check that the server's preprocessing reproduces the training dataloader's tensors (image, proprio, context, action denormalization). |

### `data_tools/`

| File | Purpose |
|---|---|
| `convert_lff_to_fastwam.py <src> <dst>` | Key-renamed copy of the LeRobot v2.1 replay dataset: `image`, `wrist_image`, `state`, `actions` -> `observation.images.image`, `observation.images.wrist_image`, `observation.state`, `action`. Parquet rewritten with values untouched, videos symlinked, meta keys renamed. |
| `verify_fastwam_dataset.py <src> <dst> <out.json>` | Reads windows through FastWAM's own loader and compares state, action, padding, task and both cameras against the source parquet and an independent PyAV decode. |
| `compute_dataset_stats.py <out_dir> task=lff_uncond_2cam224_1e-4` | Writes `dataset_stats.json` once with FastWAM's own code path (so training ranks do not race on it). |

## Apply

```bash
git clone https://github.com/XPolicyLab/XPolicyLab && cd XPolicyLab
git checkout 5d0be1499634d3176258c8f2e31f5fe816497b0a
git apply --check /path/to/policy_servers/fastwam/lff.patch
git apply /path/to/policy_servers/fastwam/lff.patch
cd policy/FastWAM/FastWAM      # all commands below run here; install FastWAM as its README describes
export PYTHONPATH=$PWD/src:$PWD
```

The server additionally needs `msgpack` and `websockets`. Upstream's `policy/FastWAM/.gitignore` ignores `data/`,
so `git status` does not list the new `configs/data/lff_2cam.yaml`; it is applied all the same.

## Paths (environment variables)

| Variable | Used by | Meaning | Default (relative to `policy/FastWAM/FastWAM`) |
|---|---|---|---|
| `LFF_FASTWAM_DATA` | `configs/data/lff_2cam.yaml` | converted dataset (`convert_lff_to_fastwam.py` output) | `./data/lffbench_fastwam` |
| `LFF_FASTWAM_NORM_STATS` | `configs/data/lff_2cam.yaml` | `dataset_stats.json` | unset = computed by the first run (upstream behavior) |
| `LFF_FASTWAM_TEXT_CACHE` | `configs/data/lff_2cam.yaml` | umt5 prompt-embedding cache | `./data/text_embeds_cache/lffbench` |
| `LFF_FASTWAM_ACTION_DIT` | `configs/task/lff_uncond_2cam224_1e-4.yaml` | ActionDiT backbone `.pt` | `checkpoints/ActionDiT_linear_interp_Wan22_alphascale_1024hdim.pt` |
| `DIFFSYNTH_MODEL_BASE_PATH` | upstream | directory holding `Wan-AI/Wan2.2-TI2V-5B/` (DiT `.safetensors`, `Wan2.2_VAE.pth`, `models_t5_umt5-xxl-enc-bf16.pth`) and `Wan-AI/Wan2.1-T2V-1.3B/google/umt5-xxl/` (tokenizer) | `./checkpoints` |

They are resolved by OmegaConf (`${oc.env:...}`). The training run writes the resolved config to
`<run>/config.yaml`, which the server reads.

## Fine-tuning

Data preparation:

```bash
python /path/to/data_tools/convert_lff_to_fastwam.py <replay_dataset> <converted_dataset>
python /path/to/data_tools/verify_fastwam_dataset.py <replay_dataset> <converted_dataset> verify.json   # optional
export LFF_FASTWAM_DATA=<converted_dataset> LFF_FASTWAM_TEXT_CACHE=<cache_dir> DIFFSYNTH_MODEL_BASE_PATH=<weights_dir>
python /path/to/data_tools/compute_dataset_stats.py <stats_dir> task=lff_uncond_2cam224_1e-4
export LFF_FASTWAM_NORM_STATS=<stats_dir>/dataset_stats.json
python scripts/precompute_text_embeds.py task=lff_uncond_2cam224_1e-4
python scripts/preprocess_action_dit_backbone.py --model-config configs/model/fastwam.yaml \
    --output checkpoints/ActionDiT_linear_interp_Wan22_alphascale_1024hdim.pt --device cuda --dtype bfloat16
```

Training (16 devices x 16 = global batch 256; for several nodes set `NNODES`, `NODE_RANK`, `MASTER_ADDR`, `MASTER_PORT`
as for upstream):

```bash
bash scripts/train_zero1.sh 16 task=lff_uncond_2cam224_1e-4
```

Facts of the paper's run:

- Model: FastWAM (MoT) = Wan2.2-TI2V-5B video expert + ActionDiT action expert (interpolated from the Wan2.2 DiT by
  upstream `preprocess_action_dit_backbone.py`), all DiT parameters and the proprio encoder trained; bf16, DeepSpeed ZeRO-1.
- Inputs: 2 views (agentview, wrist), each resized 256 -> 224 and tiled side by side [agentview | wrist] = 224x448,
  upright (no 180-degree rotation as in LIBERO); the current 8-D state (eef xyz, eef axis-angle, two finger joints) as
  one proprio token; prompt `"A video recorded from a robot's point of view executing the following instruction: {task}"`,
  umt5, 128 tokens (2 of the 36 training prompts are truncated).
- Output: chunks of 32 7-D actions at 20 Hz with 9 video frames (`num_frames` 33, `action_video_freq_ratio` 4).
- Optimization: AdamW, lr 1e-4, 5% linear warmup then cosine, weight decay 1e-2, global batch 256; schedule set for
  10 epochs (17,880 steps). The checkpoint used in the paper is step 12,000 (about 6.7 epochs),
  `weights/step_012000.pt`. As upstream, DeepSpeed does not apply `max_grad_norm` (no `gradient_clipping` in
  `scripts/ds_configs/ds_zero1_config.json`).
- Data: the benchmark's replay dataset, successful attempts only, held-out instances excluded (511 attempts,
  457,583 frames). This training subset is not included in this release.

## Conventions

- **Gripper**: the model is trained on the benchmark's native gripper (action[6] -1 = open, +1 = close) and outputs it
  as is. Upstream's LIBERO eval (`experiments/libero`) inverts the gripper (`invert_gripper_action`) and binarizes it;
  an evaluation in this benchmark must **not** flip or binarize it. The server returns continuous values clipped to [-1, 1].
- **Normalization**: global min/max to [-1, 1] (upstream `min/max`, not stepwise) from `dataset_stats.json`, for
  both state and action. Every action dimension has min -1 / max +1 in this data, so action normalization is the
  identity. Serving must use the same `dataset_stats.json` (a copy is written to every run directory).

## Serving and evaluation

The server needs a run directory with `config.yaml`, `dataset_stats.json` and `checkpoints/weights/step_N.pt`
(the layout a training run writes; `--run-dir` if the weights file lives elsewhere), plus the Wan2.2 files under
`DIFFSYNTH_MODEL_BASE_PATH` (VAE always; umt5 only for prompts not in the training text cache, e.g. the per-instance
instructions of held-out instances, which are then encoded once on first use).

```bash
python experiments/lff/policy_server.py --ckpt <run>/checkpoints/weights/step_012000.pt \
    --host 0.0.0.0 --port 18000 [--text-cache-dir <cache_dir>] [--preload-text-encoder]
```

It prints `POLICY READY` when listening; 10 denoising steps (the run's `eval_num_inference_steps`), horizon 32, seed
`seed * 100000 + request index`. `--text-cache-dir` points at the prompt cache when it is not at the path stored in
`config.yaml`. Then, from the benchmark code root (the evaluator executes 10 of the 32 actions per chunk):

```bash
python scripts/vla_eval.py run --policy ws://HOST:18000 --set sets/vla_heldout.txt --k 3 --replan 10 \
    --out results/vla/fastwam
python scripts/vla_eval.py report results/vla/fastwam     # A1 / A3 columns = A@1 / A@3; the paper's Table 1 uses the "all except L1" row
```

Optional check that serving preprocessing matches training (needs the converted dataset and its source):

```bash
python experiments/lff/check_preprocess_parity.py <run> <replay_dataset> parity.json 24   # expects "ok": true
```
