# pi0.5 reference adapter (openpi)

This directory holds the changes we made to openpi to fine-tune pi0.5 on the benchmark's agent replays and to serve
the fine-tuned checkpoint to the benchmark's VLA evaluator (`lffbench/vla.py`, `scripts/vla_eval.py`). The server is
openpi's own policy and websocket server, so it speaks the protocol documented in `scripts/example_policy_server.py`:
the request carries `observation/image` and `observation/wrist_image` (256x256x3 uint8), `observation/state` (8,) and
`prompt`; the reply is `{"actions": (10, 7)}`.

- Upstream: https://github.com/Physical-Intelligence/openpi
- Commit: `15a9616a00943ada6c20a0f158e3adb39df2ccac`
- License: Apache-2.0 (upstream). `lff.patch` is a modification of that code and is released under the same license.

## What `lff.patch` changes

- `src/openpi/training/config.py`: adds the `pi05_lff` train config (`pi05_libero` with our dataset); reads the
  environment variables `LFF_DATASET_REPO_ID` and `PI05_BASE_PARAMS` (below).
- `scripts/serve_pi05_lff.py` (new): serves a `pi05_lff` checkpoint on the openpi websocket protocol, with the dataset
  repo id passed explicitly so the checkpoint's norm stats are found.
- `src/openpi/policies/libero_policy.py`: optional `observation/initial_image` input in the unused third image slot;
  without that key (training and the evaluator never send it) the model inputs are identical to upstream.
- `src/openpi/models/model.py`: `restore_params` accepts the checkpoint metadata layout of newer orbax versions.
- `src/openpi/training/data_loader.py`: allows multi-host data loading, with a per-process shuffling seed.
- `scripts/train.py`: logs first-batch images only when running as a single process.
- `packages/openpi-client/.../websocket_client_policy.py`: optional `open_timeout` for the client connection.

## Apply

```bash
git clone https://github.com/Physical-Intelligence/openpi.git
cd openpi
git checkout 15a9616a00943ada6c20a0f158e3adb39df2ccac
git apply /path/to/policy_servers/pi05/lff.patch
GIT_LFS_SKIP_SMUDGE=1 uv sync && GIT_LFS_SKIP_SMUDGE=1 uv pip install -e .   # openpi's own install
```

## Fine-tuning recipe

- Config `pi05_lff`: identical to openpi's `pi05_libero` except the dataset. Batch 256, cosine schedule with 10k
  warmup steps to a peak lr of 5e-5 (flat afterwards: decay lr = peak lr), AdamW with gradient clipping 1.0, EMA
  0.999, action horizon 10, no state input (`discrete_state_input=False`), initialized from the official `pi05_base`.
- Checkpoint used in the paper: 50k steps (openpi saves it as step directory `49999`). The config keeps
  `pi05_libero`'s 30k default; pass `--num-train-steps=50000`. (Our run trained to 30k and was resumed to 50k; with
  the flat schedule this is the same recipe.)
- Training data: the benchmark's agent-replay dataset converted to LeRobot format with openpi's LIBERO keys
  (`image`, `wrist_image`, `state`, `actions`, task string as prompt). Only successful attempts are kept, one episode
  per successful attempt so action chunks never cross attempts; the evaluator's settle frames are removed; the
  held-out evaluation instances (`sets/vla_heldout.txt`) are excluded. Its position actions are 0.1 m per step
  (LIBERO: 0.05 m), which is why it gets its own norm stats.
- The dataset is not included in this release. Place your own as a local LeRobot dataset at `$HF_LEROBOT_HOME/<repo id>` and set
  `LFF_DATASET_REPO_ID=<repo id>` (default `lff_sft`). `PI05_BASE_PARAMS` defaults to
  `gs://openpi-assets/checkpoints/pi05_base/params` (the path openpi's own pi0.5 configs use); point it at a local
  copy of those params if you have one.

```bash
export HF_LEROBOT_HOME=/path/to/lerobot_datasets   # contains <repo id>/
export LFF_DATASET_REPO_ID=<repo id>
uv run scripts/compute_norm_stats.py --config-name pi05_lff
XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 uv run scripts/train.py pi05_lff --exp-name=<exp> --num-train-steps=50000
```

## Serve and evaluate

```bash
# in the openpi checkout
uv run scripts/serve_pi05_lff.py --dir checkpoints/pi05_lff/<exp>/49999 --repo-id <repo id> --port 18000
```

`--repo-id` is required: openpi loads the norm stats from the checkpoint under the dataset's repo id
(`<step>/assets/<repo id>/norm_stats.json`), so it must be the repo id the checkpoint was trained with (stock
`scripts/serve_policy.py` would take the config's default instead). The server prints `POLICY READY` once loaded
(the first request then compiles, which can take several minutes) and listens on 127.0.0.1; run the evaluator on
the same host or forward the port.

```bash
# in the benchmark checkout; pi0.5 executes 5 of the 10 actions per chunk
python scripts/vla_eval.py run --policy ws://HOST:PORT --set sets/vla_heldout.txt --k 3 --replan 5 --out results/vla/pi05
python scripts/vla_eval.py report results/vla/pi05     # A@1 / A@3
```
