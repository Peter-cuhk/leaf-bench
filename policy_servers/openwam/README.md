# OpenWAM-alpha reference adapter (fine-tuning and serving)

This directory contains the changes we made to OpenWAM to fine-tune OpenWAM-alpha on the benchmark's replay data and
serve it to the VLA evaluator (`scripts/vla_eval.py`, Section 6 of the top-level README). It ships as a patch against
the public upstream code, not as a copy of it.

| | |
|---|---|
| Upstream repository | https://github.com/KraHsu/OpenWAM |
| Commit | `782e3133f674449e2986754cfc5f7c4e204835a2` |
| License | Apache-2.0 (upstream). The patch is released under the same license. |

## Files

`lff.patch`: `git diff` relative to the OpenWAM repository root. It adds five files and registers the dataset.

| File | Change |
|---|---|
| `openwam/dataloader/lff.py` (new) | `LFFDataset`: reads the benchmark's LeRobot v2.1 replay dataset (one parquet and two videos per episode) and maps it to OpenWAM-alpha's LIBERO contract (`native_delta_eef10` in action/state slots 0:10, min-max normalized, rot6d kept raw, gripper +1 = open). Frames are the 384x320 L-shaped canvas: agent view on top, wrist view bottom-left. Windows of 33 steps give 9 frames (stride 4) and 32 actions. It also provides `lff_action7_to_eef10` / `eef10_to_lff_action7` / `lff_state8_to_eef10`, which the server reuses. |
| `openwam/dataloader/registry.py` | Registers the reader as dataset type `lff` (two lines). |
| `configs/dataloader/lff.yaml` (new) | Dataloader config (`type: lff`). |
| `configs/train_lff.yaml` (new) | Training config: `dual_system` model with `joint_self_attn` (same architecture as the pretrained foundation checkpoint), warm start from that checkpoint, lr 1e-4 cosine with 5% warmup, AdamW, ZeRO-2, bf16. |
| `scripts/compute_lff_stats.py` (new) | Writes the normalization stats `.npy` in the format of OpenWAM-alpha's LIBERO stats. |
| `benchmarks/lff/policy_server.py` (new) | openpi-websocket policy server for `vla_eval.py`. It builds inputs exactly as the training reader does, runs OpenWAM's `JointInferenceEngine`, and returns `{"actions": (32, 7)}` in the benchmark's convention (gripper +1 = close, clipped to [-1, 1]). |

The paper's checkpoint was trained with these files on an earlier OpenWAM version. With the paths filled in, the
composed training config on this commit equals that run's, except for an optional module that run had switched off
and two checkpoint-saving defaults.

## Apply

```bash
git clone https://github.com/KraHsu/OpenWAM && cd OpenWAM
git checkout 782e3133f674449e2986754cfc5f7c4e204835a2
git apply --check /path/to/policy_servers/openwam/lff.patch
git apply /path/to/policy_servers/openwam/lff.patch
export PYTHONPATH=$PWD TMPDIR=/tmp      # install OpenWAM and its environment as its README describes
```

The server additionally needs `msgpack` and `websockets`.

## Paths (environment variables)

| Variable | Used by | Meaning | Default |
|---|---|---|---|
| `LFF_OPENWAM_DATA` | `configs/dataloader/lff.yaml` | the replay dataset (LeRobot v2.1, keys `image`, `wrist_image`, `state`, `actions`) | `/path/to/lff_replay_dataset` |
| `LFF_OPENWAM_NORM_STATS` | `configs/dataloader/lff.yaml` | output of `compute_lff_stats.py` | `./checkpoints/lff_normalization_stats.npy` |
| `OPENWAM_ALPHA_FOUNDATION` | `configs/train_lff.yaml` | OpenWAM-alpha pretrained foundation checkpoint | `./checkpoints/OpenWAM-Alpha-Pretrain-Foundation-Model/checkpoint_step_154000.safetensors` |
| `WAN22_TI2V_5B` | `configs/train_lff.yaml` | Wan2.2-TI2V-5B directory (video backbone) | `./checkpoints/Wan2.2-TI2V-5B` |
| `LFF_OPENWAM_OUTPUT` | `configs/train_lff.yaml` | parent of run directories | `./outputs/lff-openwam` |

## Data

The adapter reads the benchmark's replay dataset directly (the same LeRobot v2.1 layout the pi0.5 adapter trains
on), with no conversion step. The paper trained on the successful attempts of the training instances, with the
held-out instances excluded: 511 attempts and 457,583 frames, giving 441,231 windows. The fine-tuned weights and this
dataset are not part of this release.

```bash
python scripts/compute_lff_stats.py "$LFF_OPENWAM_DATA" "$LFF_OPENWAM_NORM_STATS"
python scripts/train.py --config-name train_lff --cfg job --resolve     # check the composed config
```

## Fine-tuning (the paper's checkpoint)

The paper trained on 16 devices: 8 per device with gradient accumulation 2, for a global batch of 256.

```bash
# stage 1: 12,000 optimizer steps (about 7 epochs) from the pretrained foundation model
bash scripts/train.sh --config-name train_lff \
  training.batch_size=8 training.gradient_accumulation_steps=2 training.max_steps=24000 training.save_steps=4000
# stage 2: warm start from stage 1's final weights (no optimizer state), lr 5e-5, new data order
bash scripts/train.sh --config-name train_lff \
  training.finetune_ckpt_path=<stage1 run>/training/checkpoint_step_24000.safetensors \
  training.learning_rate=5e-5 project.seed=43 \
  training.batch_size=8 training.gradient_accumulation_steps=2 training.max_steps=24000 training.save_steps=3448
```

`max_steps` and `save_steps` count micro-steps (2 per optimizer step here). The paper's Table 1 uses stage 2's
`checkpoint_step_17240.safetensors` (12k + 8.6k optimizer steps, about 12 epochs in total).

## Serve and evaluate

```bash
python benchmarks/lff/policy_server.py --ckpt-dir <run>/training --ckpt-name checkpoint_step_17240.safetensors --port 18000
# wait for "POLICY READY", then from the benchmark repository:
python scripts/vla_eval.py run --policy ws://127.0.0.1:18000 --set sets/vla_heldout.txt --k 3 --replan 10 \
    --out results/vla/openwam
python scripts/vla_eval.py report results/vla/openwam
```

`--ckpt-name` defaults to the latest checkpoint in `--ckpt-dir`. The server refuses checkpoints that were not
trained with `dataloader.type=lff`. Each request is sampled with seed `seed * 100000 + request number`
(`--seed`, default 0). `--denoise-steps` overrides `configs/deploy.yaml` (the paper used the default), and
`--compile` enables `torch.compile`. The paper ran one server per device with `--replan 10`, which is OpenWAM's
LIBERO inference horizon.
