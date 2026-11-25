# DM0.5-MEM reference adapter for LFF Bench

Fine-tuning and serving code for the DM0.5-MEM baseline of the paper. It is a patch on top of OpenDM plus a few
data tools; it contains no model weights and no data.

- Upstream: OpenDM, https://github.com/dexmal/opendm, commit `03f799120d425ead51d9482bb1da950b6dabade9`,
  Apache License 2.0. `lff.patch` and the files in `data_tools/` are derived work under the same license.
- Base weights: `Dexmal/DM05-MEM` on the Hugging Face Hub (revision `d680e4240fb19507ce9edbe5600c15e1d1eb44a3`).
- Training data: the benchmark's replay dataset (LeRobot v2.1; not included in this release). Only successful attempts
  from the training instances are used; held-out instances are excluded.

## Files

| File | Content |
|---|---|
| `lff.patch` | `git diff` against the OpenDM commit above (6 files, listed below) |
| `opendm/dataset/lff.py` (new) | registers the converted dataset as `lff_v15_34tasks` (2 cameras, Franka, 8-d state, 20 fps); root from `LFF_DM05_DATA` |
| `playground/dm05_mem_lff.py` (new) | training / inference config: OpenDM's LIBERO recipe for actions and state plus the MEM history path (32 slots at 1 Hz) |
| `playground/lff_policy_server.py` (new) | openpi websocket policy server for `scripts/vla_eval.py`; per-connection, per-attempt frame history |
| `opendm/exp/dm05_exp.py` | opt-in `history_vision_no_grad` model flag |
| `opendm/model/dm05/dm05_arch.py` | implements it: history frames go through the vision tower without gradients (forward values unchanged) |
| `opendm/trainer/trainer.py` | opt-in warm start from another run's checkpoint (weights + re-sharded optimizer), continuation LR schedule over samples, extra saves and bf16 weight exports at given steps, `fsdp_mode`, single-process FSDP test hook. Defaults are upstream behaviour |
| `data_tools/convert_lff_to_dm05.py` | LeRobot replay dataset -> OpenDM JSONL + JPEG frames (q95, 4:4:4, upright); strips one trailing "." from the prompt |
| `data_tools/compute_norm_stats.py` | precomputes OpenDM quantile normalization stats (chunk 10) with OpenDM's own data path |
| `data_tools/verify_dm05_dataset.py` | reads the converted set back through OpenDM and checks states, action chunks, images, history and prompts against the source |
| `data_tools/check_server_parity.py` | checks that the policy server builds exactly the model inputs the training data path builds |

## Environment variables

| Variable | Used by | Meaning |
|---|---|---|
| `DM05_MEM_CHECKPOINT` | `playground/dm05_mem_lff.py` | pretrained DM0.5-MEM weights (local copy of `Dexmal/DM05-MEM`); default `./checkpoints/DM05-MEM` |
| `LFF_DM05_DATA` | `opendm/dataset/lff.py`, data tools | converted OpenDM dataset root (holds `jsonl/` and `images/`); default `./data/lffbench_dm05` |
| `DM05_MEM_LFF_OUTPUT` | `playground/dm05_mem_lff.py` | parent of the default run dir (`<it>/dm05_mem_lff`); default `user_checkpoints`; `--trainer-config.output-dir` overrides it |
| `LFF_LEROBOT_DATA` | data tools | source LeRobot replay dataset (training split) |
| `OPENDM_ROOT` | `compute_norm_stats.py`, `verify_dm05_dataset.py`, `check_server_parity.py` | OpenDM checkout with `lff.patch` applied; default `.` |

## Apply

```bash
git clone https://github.com/dexmal/opendm && cd opendm
git checkout 03f799120d425ead51d9482bb1da950b6dabade9
git apply /path/to/policy_servers/dm05_mem/lff.patch
# install OpenDM's dependencies as in its README; the server also needs msgpack and websockets
```

## Data preparation

```bash
export OPENDM_ROOT=$PWD PYTHONPATH=$PWD
export LFF_LEROBOT_DATA=/path/to/lff_replay_train LFF_DM05_DATA=/path/to/lff_dm05
python /path/to/data_tools/convert_lff_to_dm05.py --workers 8
python /path/to/data_tools/compute_norm_stats.py --out-dir $LFF_DM05_DATA/norm_stats/chunk10 --chunk 10
python /path/to/data_tools/verify_dm05_dataset.py --n 400 --norm-stats $LFF_DM05_DATA/norm_stats/chunk10/norm_stats.json
```

## Fine-tuning recipe (as used in the paper)

- Initialization: pretrained DM0.5-MEM (all non-embedding parameters trained, embeddings frozen as upstream).
- Inputs: agentview and wrist camera at 448 px (256 px frames padded/resized by OpenDM), plus 32 earlier agentview
  frames at 1 Hz from the current attempt as history (frames t-20k, k = 32..1, that exist; missing slots padded).
  Training episodes are single attempts, so history never crosses an attempt boundary. No proprioceptive input
  (`add_state=False`). Prompt = task string with one trailing "." removed.
- Actions: chunk of 10 at 20 Hz in the benchmark's convention (OSC delta xyz and axis-angle in [-1, 1], gripper
  -1 open / +1 close), absolute action mode, quantile normalization with clipping; all 10 actions are executed.
- Optimizer: MuonAdamW, peak lr 2.5e-5, cosine decay to 0.1x, FSDP (`shard_grad_op`), bf16, gradient checkpointing.
- Two stages on 16 accelerators:
  1. global batch 128 (8 per device), warmup 500 steps, cosine over a planned 6,000 steps; stopped after
     checkpoint-3000 (384,000 samples).
  2. warm start from stage-1 checkpoint-3000 including optimizer state, global batch 256 (16 per device), history
     frames encoded without vision-tower gradients (`--model-config.history-vision-no-grad`), one cosine over the
     samples of a 7-epoch run (continuing stage 1's warmup, 200-step bridge from stage 1's last lr), bf16 weight
     exports at the epoch boundaries.
- Checkpoint used in the paper: stage-2 step 9,213 (`exports/step-9213`, 6 epochs of samples counting stage 1).
- Training prefix length: at most 1,231 tokens (`model_max_length` 1280).

```bash
export PYTHONPATH=$PWD DM05_MEM_CHECKPOINT=/path/to/DM05-MEM LFF_DM05_DATA=/path/to/lff_dm05
NORM=$LFF_DM05_DATA/norm_stats/chunk10
# stage 1 (the paper's run was stopped after checkpoint-3000)
torchrun --nproc_per_node=16 playground/dm05_mem_lff.py --task train \
  --data-config.norm-stats-root $NORM --trainer-config.output-dir runs/stage1 \
  --trainer-config.per-device-train-batch-size 8 --trainer-config.num-train-steps 6000 \
  --trainer-config.save-steps 1000 --trainer-config.save-total-limit 2 \
  --optimizer-config.warmup-steps 500 --trainer-config.dataloader-num-workers 8
# stage 2
torchrun --nproc_per_node=16 playground/dm05_mem_lff.py --task train \
  --data-config.norm-stats-root $NORM --trainer-config.output-dir runs/stage2 \
  --model-config.history-vision-no-grad --trainer-config.fsdp-mode shard_grad_op \
  --trainer-config.per-device-train-batch-size 16 --trainer-config.num-train-steps 10999 \
  --trainer-config.save-steps 1000 --trainer-config.save-total-limit 1 \
  --trainer-config.export-at-steps 3857 5642 7428 9213 10999 \
  --trainer-config.init-from-checkpoint runs/stage1/checkpoint-3000 \
  --trainer-config.lr-cont-total-samples 3199504 --trainer-config.lr-cont-samples-offset 384000 \
  --trainer-config.lr-cont-warmup-samples 64000 --trainer-config.lr-cont-bridge-steps 200 \
  --trainer-config.seed 1 --trainer-config.dataloader-num-workers 8 --trainer-config.logging-steps 10
```

Every checkpoint and export carries the `norm_stats.json` used for denormalization at inference.

## Serving and evaluation

```bash
# in the patched OpenDM checkout
python playground/lff_policy_server.py --ckpt runs/stage2/exports/step-9213 --host 0.0.0.0 --port 18000
```

The server prints `POLICY READY` when loaded. Per request it JPEG-encodes (q95, 4:4:4) and decodes the current
and history frames exactly as in training, strips one trailing "." from the prompt, runs OpenDM's inference
(10 denoising steps) and returns `{"actions": (10, 7)}` clipped to [-1, 1]. It keeps the agentview frames of the
current attempt keyed by `lff/attempt_step` and clears them when the step returns to 0; history is kept per
websocket connection. Requests without `lff/attempt_step` are rejected, so the evaluator must run with
`--send-step`, and `--replan` must divide 20 (the paper uses 10).

From the benchmark root:

```bash
python scripts/vla_eval.py run --policy ws://HOST:18000 --set sets/vla_heldout.txt --k 3 --replan 10 --send-step \
  --out results/vla/dm05_mem
python scripts/vla_eval.py report results/vla/dm05_mem      # A@1 / A@3
```

Supplementary variants (all off by default): `--no-history` (no history frames), `--history-current` (every
history slot filled with the current frame) and `--outcome-tag success` (for a model trained on successful and
failed attempts whose prompts end in `"\nOutcome: success"` / `"\nOutcome: failure"`; its data converter is not
included here).
