<div align="center">

<h1>LEAF: Do Agent-as-Policy Robots Notice and Fix Their Own Failures?</h1>

<p><b>LEAF</b> (<b>Lea</b>rning From <b>F</b>ailure Benchmark): 40 manipulation tasks built around hidden traps that blind retries cannot solve</p>

<p>
Yuxiang Xie<sup>1,2</sup>, Chenyu Zhang<sup>3</sup>, Ho-Jui Fang<sup>3</sup>, LU Enqiao<sup>1</sup>, Yu-Chiao Huang<sup>3</sup>, Xuanting Ding<sup>3</sup>,
Jiaxin Fang<sup>2</sup>, Junqi Jing<sup>2</sup>, Pingyue Sheng<sup>2,3</sup>, Weikang Wan<sup>2,4</sup>, Yuxiang Gao<sup>2,&dagger;</sup>, Mengdi Xu<sup>3,&dagger;</sup>
<br>
<sup>1</sup>The Chinese University of Hong Kong, Shenzhen &nbsp; <sup>2</sup>COCOMatrix &nbsp; <sup>3</sup>Tsinghua University &nbsp; <sup>4</sup>University of California, San Diego
<br>
<sup>&dagger;</sup>Corresponding authors
</p>

<h3>
<a href="https://peter-cuhk.github.io/LEAF/">Project Page</a> |
Paper (arXiv, coming soon) |
<a href="https://huggingface.co/datasets/PeterXie666/lff-bench/tree/v1.8">Replay Dataset</a> |
<a href="TASKS.md">Tasks</a> |
<a href="#-results">Results</a>
</h3>

<p>
<a href="https://peter-cuhk.github.io/LEAF/"><img alt="Project page" src="https://img.shields.io/badge/Project-Page-4c8c4a?style=flat-square&labelColor=64748b" height="22"/></a>&nbsp;
<a href="https://huggingface.co/datasets/PeterXie666/lff-bench/tree/v1.8"><img alt="Dataset" src="https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-v1.8-475569?style=flat-square&labelColor=64748b" height="22"/></a>&nbsp;
<img alt="Python 3.10" src="https://img.shields.io/badge/Python-3.10-475569?style=flat-square&labelColor=64748b&logo=python&logoColor=white" height="22"/>&nbsp;
<img alt="MuJoCo 3.2" src="https://img.shields.io/badge/MuJoCo-3.2-475569?style=flat-square&labelColor=64748b" height="22"/>&nbsp;
<a href="LICENSE"><img alt="License MIT" src="https://img.shields.io/badge/License-MIT-475569?style=flat-square&labelColor=64748b" height="22"/></a>
</p>

</div>

<p align="center"><img src="assets/teaser.jpg" width="95%"></p>
<p align="center"><em><b>LEAF at a glance.</b> (a) Robot and agent harnesses are interchangeable above one MCP interface; an agent
attempts, fails, reflects and retries, repairing within the attempt or retrying after a reset. (b) The five causes of
first-attempt failure, and a long-horizon task (L6). (c) First-attempt success across the five causes for six models,
and the replay dataset.</em></p>

## News

- **November 2026**: Released the code (40 tasks, agent interface, Claude Code / Codex reproduction, VLA / WAM
  evaluation and adapters) and the replay dataset v1.8.

## ✨ Highlights

- 🪤 **40 tasks with hidden traps.** 34 single-cause tasks span five failure causes: execution offsets (L1),
  disturbed states (L2), infeasible strategies (L3), misjudged geometry (L4) and misjudged physics (L5). Six
  long-horizon tasks (L6) chain several traps. Repeating the first strategy does not solve them; the cause only shows
  up through interaction.
- 🔌 **One MCP interface, interchangeable harnesses.** Agents act through `robot`, `shell` and `view_images` tools.
  Claude Code and Codex run unmodified on top of it, in an isolated sandbox, with pinned CLI versions.
- 🧪 **An evaluator that separates recovery from luck.** Each instance gets up to three attempts with retained
  history. Outcomes split into clean success (CS), in-attempt repair (IR), cross-attempt recovery (XR) and failure
  (F), reported as A@1 / A@3 and compared against memory-free retries.
- 🤖 **VLA / WAM evaluation.** The same tasks through a 20 Hz end-effector action interface (openpi websocket
  protocol), with reference adapters for π0.5, FastWAM, DM0.5-MEM and OpenWAM-α.
- 📦 **Replay dataset.** 3,303 trajectories (1,043 successful, 2,260 failed), 6.45M control steps and 89.6 simulated
  hours in LeRobot format, with the agents' reasoning traces.

## Blind retry versus learning from failure

<p align="center"><img src="assets/retry_vs_learn.jpg" width="60%"></p>
<p align="center"><em>A retry can fix a slip. The stalled clockwise turn is a trap: the agent has to read the blockage as evidence and
turn the key the other way. This is instance <code>l7_key_turn:3000</code> (<code>sets/examples.txt</code>); the panels are
scripted reference executions.</em></p>

<p align="center"><img src="assets/protocol.jpg" width="95%"></p>
<p align="center"><em><b>Protocol in action.</b> An L3 rollout with GPT-6 Astra in Codex. The first attempt fails to pick up a thin
card. After the scene is reset with history retained, the agent slides the card to a free edge, grasps the overhang and
places it in the bin. The agent harness calls the MCP tools; the evaluator returns the attempt verdict.</em></p>

## 🏆 Results

All numbers are from the paper. Agents: 120 instances (40 tasks × 3), up to three attempts with retained history,
high reasoning effort, no robot harness. VLA / WAM: fine-tuned on successful replays of two instances per single-cause
task and tested on the 31 held-out L2–L5 instances (L1 is omitted because its offset sits in the agents' motion
command, which direct actions bypass).

**Main results.** A@1: first-attempt success. A@3: success within three attempts. L1–L5 columns are A@1 (%).

| Policy | Agent harness | L1 | L2 | L3 | L4 | L5 | A@1 (%) ↑ | A@3 (%) ↑ | Tokens / run ↓ |
|:--|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| ***Agent-as-Policy*** | | | | | | | | | |
| **GPT-6 Astra** | Codex | 88.9 | 70.0 | 91.7 | 20.0 | 33.3 | **50.0** | **86.7** | 4.3M |
| GPT-6.1-Sol | Codex | 88.9 | 70.0 | 83.3 | 20.0 | 25.0 | 47.5 | 75.0 | 5.0M |
| Opus 5.5 | Claude Code | 100.0 | 66.7 | 75.0 | 20.0 | 33.3 | 47.5 | 82.5 | 4.5M |
| Sonnet 5.5 | Claude Code | 44.4 | 36.7 | 66.7 | 13.3 | 19.4 | 26.7 | 54.2 | 6.4M |
| DeepSeek V4.1 Flash | Codex | 33.3 | 0.0 | 25.0 | 0.0 | 5.6 | 7.5 | 24.2 | 23.3M |
| GPT-5.6-Sol | Codex | 0.0 | 0.0 | 25.0 | 0.0 | 16.7 | 7.5 | 20.0 | 8.9M |
| ***VLA*** | | | | | | | | | |
| π0.5 (SFT) | – | – | 0.0 | 25.0 | 0.0 | 8.3 | 6.5 | 22.6 | – |
| **DM0.5-MEM** (SFT) | – | – | 10.0 | 50.0 | 20.0 | 8.3 | **16.1** | 19.4 | – |
| ***WAM*** | | | | | | | | | |
| FastWAM (SFT) | – | – | 10.0 | 25.0 | 0.0 | 0.0 | 6.5 | 6.5 | – |
| **OpenWAM-α** (SFT) | – | – | 0.0 | 50.0 | 20.0 | 0.0 | 9.7 | 19.4 | – |

Tokens / run: input (including cached) plus output tokens, averaged over the 120 instances. VLA / WAM overall scores
use the 31 held-out instances.

**Agent outcomes** (% of 120 instances, L1–L6).

| Agent | CS (%) | IR (%) | XR (%) | F (%) |
|:--|--:|--:|--:|--:|
| **GPT-6 Astra** | 6.7 | 43.3 | 36.7 | 13.3 |
| GPT-6.1-Sol | 5.0 | 42.5 | 27.5 | 25.0 |
| Opus 5.5 | 15.0 | 32.5 | 35.0 | 17.5 |
| Sonnet 5.5 | 3.3 | 23.3 | 27.5 | 45.8 |
| DeepSeek V4.1 Flash | 0.0 | 7.5 | 16.7 | 75.8 |
| GPT-5.6-Sol | 0.0 | 7.5 | 12.5 | 80.0 |

CS: clean success. IR: success after a repair within the attempt. XR: success on a later attempt. F: no success within
three attempts. In the paper, the split between CS and IR was settled by reviewing the run logs (section 4.5).

<details>
<summary><b>Harness comparisons</b> (robot harnesses and agent harnesses)</summary>

**Robot harnesses.** gpt-6.1-sol in Codex, high reasoning effort, 120 instances. Ports of the external harnesses
follow the benchmark's protocol. The ports and the LEAF-Lite prompt are not part of this repository.

| Robot harness | A@1 (%) | A@3 (%) | Tokens / run | Subgoal restoration (%) ↑ | False completion claims (%) ↓ |
|:--|--:|--:|--:|--:|--:|
| None (direct) | 47.5 | 75.0 | 5.0M | 25 | 22 |
| RPent | 48.3 | 84.2 | 3.6M | 33 | 28 |
| SenseNova-RoboRSI | 45.8 | 75.8 | 5.2M | 25 | 22 |
| EmbodiedEvo | 49.2 | 79.2 | 5.3M | 50 | 28 |
| **LEAF-Lite** (ours) | **52.5** | **90.0** | **3.5M** | **60** | **14** |

**Agent harnesses.** High reasoning effort, no robot harness, 120 instances each.

| Model | Agent harness | A@1 (%) | A@3 (%) | Tokens / run |
|:--|:--|--:|--:|--:|
| DeepSeek V4.1 Flash | Codex | 7.5 | 24.2 | 23.3M |
| | Claude Code | 7.5 | 25.0 | 19.4M |
| | DeepSeek Harness | 7.5 | 24.2 | 32.5M |
| Sonnet 5.5 | Codex | 25.0 | 51.7 | 7.5M |
| | Claude Code | 26.7 | 54.2 | 6.4M |
| | DeepSeek Harness | 24.2 | 49.2 | 7.3M |

</details>

<p align="center"><img src="assets/history_curves.jpg" width="60%"></p>
<p align="center"><em><b>History against memory-free retries.</b> Cumulative success after one, two and three attempts on
instances with scene resets. Wide, light bars: retained history. Narrow, dark bars: a fresh agent for each retry.</em></p>

## 📦 Replay dataset

[huggingface.co/datasets/PeterXie666/lff-bench](https://huggingface.co/datasets/PeterXie666/lff-bench/tree/v1.8)
(revision `v1.8`): every evaluation rollout as 20 Hz two-view images (agent view and wrist), proprioceptive state and
end-effector actions in LeRobot format, with per-attempt outcome labels and the agents' reasoning traces. Of the
trajectories, 2,172 come from history-retaining multi-attempt runs, 640 from memory-free retries and 491 from
single-attempt diagnostics.

| Failure category | Trajectories | Control steps (M) | Successful | Failed |
|:--|--:|--:|--:|--:|
| L1 Execution offset | 173 | 0.14 | 98 | 75 |
| L2 State restoration | 543 | 1.11 | 240 | 303 |
| L3 Infeasible strategy | 265 | 0.36 | 159 | 106 |
| L4 Misjudged geometry | 661 | 1.19 | 140 | 521 |
| L5 Misjudged physics | 1,341 | 2.00 | 367 | 974 |
| L6 Chained long-horizon | 320 | 1.65 | 39 | 281 |
| **Total** | **3,303** | **6.45** | **1,043** | **2,260** |

## 🗂 Tasks

<p align="center"><img src="assets/task_grid.jpg" width="95%"></p>
<p align="center"><em>Initial scenes of the 40 tasks (robot arm hidden), in the order of <a href="TASKS.md">TASKS.md</a>.</em></p>

[`TASKS.md`](TASKS.md) lists every task with its failure cause, trap, instruction, evaluation seeds and code.

## What is in this repository

The Python package is called `lffbench` (learn-from-failure bench). The repository contains:

- the 40 tasks (`lffbench/tasks/`; list, causes, traps, instructions and evaluation seeds in [`TASKS.md`](TASKS.md));
- the shared simulation layer on LIBERO / robosuite / MuJoCo (`lffbench/{envs,objects,bddl,skills,task_base}.py`);
- scripted reference policies per task (oracle / naive / adaptive / blind) and the headroom check `scripts/validate.py`;
- the agent-facing environment: the robot server that owns the simulator, the hidden variables and the success
  judgement (`lffbench/agent/robot_server.py`), the agent's isolated shell (`jail/`), the feedback levels and the
  controlled-arm texts (`lffbench/arm_specs/`);
- the evaluation harness used for the paper's main table: the benchmark's MCP server (`scripts/mcp_robot_server.py`)
  and adapters that run **Claude Code** and **Codex** on it (`lffbench/harnesses/`, `scripts/harness_run.py`), the
  batch runner (`scripts/api_batch.py`) and the scoring script (`scripts/outcomes.py`: CS / IR / XR / F, A@1, A@3,
  history gain);
- the low-level evaluation interface for VLA / WAM policies (`lffbench/vla.py`, `scripts/vla_eval.py`): a policy
  server receives camera images, proprioception and the instruction and returns 20 Hz end-effector action chunks;
- a reference driver that calls model APIs directly (`scripts/api_player.py`; OpenAI, Anthropic, Gemini, any
  OpenAI-compatible Chat Completions endpoint);
- reference adapters (fine-tuning changes + policy server) for the paper's four learned policies, as patches against
  their public upstream code: π0.5 (openpi), FastWAM, DM0.5-MEM and OpenWAM-α (`policy_servers/`).

Not included: the external robot-harness frameworks and the LEAF-Lite prompt from the paper's harness study, the
fine-tuned weights of the learned policies, and the experiment-specific analysis scripts.

## Quick start: from install to A@1 / A@3

After installing (section 2), there are three ways to evaluate a model. Each ends with first-attempt success (A@1)
and three-attempt success (A@3).

**(a) A model in your own Claude Code or Codex** (the paper's main table; section 4)

```bash
# once per CLI version and model: offline self-check against fake model APIs (nothing is billed); writes the launch
# pin (or skip it and pass --allow-unpinned to api_batch.py for a quick try)
python tests/harness_selfcheck/selfcheck.py --out /tmp/lff_selfcheck --adapters claude_code_full \
    --claude-auth oauth --claude-model claude-opus-5-5:high --write-pins
#   Codex:  --adapters codex --codex-auth chatgpt --codex-model <model>:high
# all 40 tasks x 3 instances, up to 3 attempts each (start with --tasks l1_height_bias:3000 --k 1 to try it out)
python scripts/api_batch.py start --batch my_run --harness claude_code_full --model claude-opus-5-5 --effort high \
    --jail --tasks $(grep -v '^#' sets/leaf40.txt) --k 3 --concurrency 4      # or: --harness codex --model <model>
python scripts/api_batch.py status --batch my_run                            # until every run is done
python scripts/outcomes.py --batch my_run                                    # CS / IR / XR / F, A@1, A@3, history gain
```

Any model your CLI can run works (`--model`); Codex also takes DeepSeek / OpenAI-compatible Responses endpoints
(`--codex-provider`, `--api-base-url`), Claude Code an Anthropic-compatible endpoint (`--api-base-url`).

**(b) Your own VLA or WAM policy** (section 6): serve it behind the websocket protocol documented in
`scripts/example_policy_server.py` (the file is a working skeleton; `policy_servers/` has four real ones), then

```bash
python scripts/vla_eval.py run --policy ws://127.0.0.1:18000 --set sets/vla_heldout.txt --k 3 --replan <n> --out results/vla/my_policy
python scripts/vla_eval.py report results/vla/my_policy                      # A@1, A@3 (also without L1, as in the paper)
```

**(c) A model API without a CLI** (section 5): `scripts/api_batch.py start --provider openai|anthropic|gemini|chat ...`,
scored with `scripts/outcomes.py` as in (a).

## 1. Requirements

- Linux x86_64. The agent's isolated shell uses Linux user namespaces (macOS cannot run it).
- `git`, [`uv`](https://docs.astral.sh/uv/) (it downloads Python 3.10 if the machine has none).
- OSMesa for CPU rendering (Ubuntu / Debian: `sudo apt install libosmesa6`). No GPU is needed.
- Root once, to install the isolated shell under `/opt/lffjail`.
- About 2.5 GB of disk (venv ~1.4 GB, LIBERO assets ~640 MB). One CPU core per concurrent run.
- To evaluate an agent: the Claude Code CLI and/or the Codex CLI (section 4), or an API key (section 5).

## 2. Install

```bash
bash setup/install.sh            # .venv (Python 3.10) + third_party/LIBERO (pinned commit) + .libero/config.yaml
sudo bash jail/setup_jail.sh     # the agent's isolated shell: no network, host data hidden, numpy/scipy/Pillow/OpenCV
sudo bash jail/setup_harness_jail.sh   # jail for the Claude Code / Codex process itself (section 4, --jail)
cp .env.example .env             # credentials / API keys (section 4.2 / 5)
source run_env.sh                # in every new shell
python scripts/check_setup.py    # packages, simulation + rendering, isolated shell: every line must say [ok]
```

Troubleshooting:

| symptom | fix |
|---|---|
| `jail runs` fails with `uid_map` / `Operation not permitted` | Ubuntu >= 23.10 restricts unprivileged user namespaces: `sudo sysctl -w kernel.apparmor_restrict_unprivileged_userns=0` |
| `libOSMesa.so` not found | `sudo apt install libosmesa6` |
| you prefer EGL on an NVIDIA GPU | `export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl` before `source run_env.sh` (only OSMesa was validated) |
| certificate errors from an API | add `SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt` to `.env` |

Machine-specific settings go into an optional `env.local.sh` next to `run_env.sh` (sourced by it): `LFF_VENV`,
`LIBERO_CONFIG_PATH`, `LFF_EXTRA_PYTHONPATH` (LIBERO source directory), `LFF_SANDBOX_ROOT` (parent of the agent
workspaces, default `/tmp/robotlab`), `LFF_CLAUDE_BIN`, `LFF_CODEX_BIN`, ...

## 3. Tasks without a model

Run everything from the repository root after `source run_env.sh`; `export OMP_NUM_THREADS=1` keeps parallel
simulator processes from competing for cores.

```bash
# list the registered tasks (the 40 of TASKS.md plus two protocol variants: l2_knock_restore_cross, l3_wall_flush_within)
python -c "import pkgutil,importlib,lffbench.tasks as t; from lffbench.task_base import TASKS; [importlib.import_module('lffbench.tasks.'+m.name) for m in pkgutil.iter_modules(t.__path__)]; print('\n'.join(f'{k:26s} {v.level:3s} {v.category}' for k,v in sorted(TASKS.items())))"

# scripted reference policies on the evaluation seeds: the oracle (knows the hidden variable) should succeed on
# attempt 1, the naive policy (acts on the visible prior) should fail
python scripts/validate.py --task l7_offcenter_push --seeds 3000,3001,3002 --kinds oracle,naive --k 1

# headroom curves on development seeds (1000+): succ@1..k of oracle / naive / adaptive (learns from F2 feedback) / blind
python scripts/validate.py --task l5_slide_to_target --n 20 --k 5
```

Each task file defines the scene (procedurally generated objects and a BDDL file on a LIBERO table), the instance
sampler (layout and hidden variables per seed), the success judgement, the structured F2 feedback and the scripted
policies. Generated MJCF / BDDL files are written to `assets_gen/`.

## 4. Reproducing the main results in Claude Code or Codex

In the paper, GPT-6 Astra and DeepSeek V4.1 Flash run in **Codex** (generic model configuration) and Claude Opus 5.5
and Sonnet 5.5 in **Claude Code** (full system prompt), all at high reasoning effort, with no robot harness: the
agent's only tools are the benchmark's MCP server (`robot`, `shell`, `view_images`). Every run gets a one-time HOME /
config directory, an opaque empty work directory and a process environment that is exactly a whitelist, so no user
configuration, memory, CLAUDE.md / AGENTS.md, plugins or built-in tools reach the agent. With `--jail` (used for all
runs in the paper) the CLI itself runs in a user-namespace jail as an unprivileged user with no host path visible
(the benchmark code, other runs and credentials stay out of reach); its MCP server runs outside behind a socket
relay. The model API is reached through a small local gateway that only forwards model calls and counts tokens
(`scripts/model_gateway.py`).

### 4.1 Install the CLIs

Install Claude Code and/or Codex as usual and make sure `claude` / `codex` are on `PATH` (or set `LFF_CLAUDE_BIN` /
`LFF_CODEX_BIN` to the binaries). The paper used **Claude Code 2.1.267** (Sonnet 5.5), **Claude Code 2.1.299** (Opus 5.5) and
**Codex 0.163.0** (GPT and DeepSeek models); the preset system prompt of these CLIs changes between releases, so use
these versions for an exact reproduction.

### 4.2 Authenticate

| harness | default | alternative |
|---|---|---|
| `claude_code_full` | `--claude-auth oauth`: a Claude subscription. Run `claude setup-token` and put `LFF_CLAUDE_OAUTH_TOKEN=<token>` into a file named by `LFF_CLAUDE_OAUTH_FILE` (or export `LFF_CLAUDE_OAUTH_TOKEN`) | `--claude-auth apikey`: `ANTHROPIC_API_KEY` (optional `LFF_ANTHROPIC_BASE_URL`) |
| `codex` | `--codex-auth chatgpt`: a ChatGPT subscription. Run `codex login`; the adapter copies `auth.json` from `LFF_CODEX_AUTH_HOME` (or `CODEX_HOME`, default `~/.codex`) into each run's one-time home | `--codex-auth apikey`: `OPENAI_API_KEY` (optional `LFF_OPENAI_BASE_URL`); `--codex-provider deepseek` (`DEEPSEEK_API_KEY`) or `opencode` for those Responses endpoints |

The calling shell's own Claude Code / Codex login is never inherited implicitly; only the variables above are passed.

### 4.3 Pins and the offline self-check

Before every run the adapter starts the CLI once against a local fake model server and hashes the first request
(system prompt, tool list, parameters). The launch is refused unless that hash matches a *pin* in
`lffbench/harnesses/pins/` for this CLI version, binary, model and effort. Pins include the binary's hash, so on a
new machine first run the offline self-check, which drives the real CLI against fake model APIs (no model is called,
nothing is billed) and checks tool isolation, byte-identical first messages and images, budgets and state cleanup:

```bash
python tests/harness_selfcheck/selfcheck.py --out /tmp/lff_selfcheck --adapters claude_code_full,codex --write-pins
```

It writes pins only if every check passes. Pins are per CLI version, auth mode and model: pass the auth mode you
will run with (`--claude-auth oauth` uses a dummy subscription token; `--codex-auth chatgpt` a copy of your ChatGPT
login, with every request still going to the fake server) and your model (`--claude-model` / `--codex-model
MODEL:EFFORT`). `--allow-unpinned` on `api_batch.py` launches without a pin (the preflight still runs).
The shipped pins record the fingerprints of the configurations behind the paper's reported results (`system_chars`,
tool list) for comparison.

### 4.4 Run the benchmark

40 tasks x 3 instances, k = 3 attempts, F1 feedback (success / failure only), RGB only, plus the memory-free retries,
exactly as in the paper:

```bash
# Claude Code (Opus 5.5 / Sonnet 5.5 in the paper; subscription login)
python scripts/api_batch.py start --batch main_opus --harness claude_code_full --claude-auth oauth --jail \
    --model claude-opus-5-5 --effort high --tasks $(grep -v '^#' sets/leaf40.txt) --k 3 --concurrency <cores> --video
# Codex (GPT-6 Astra in the paper; ChatGPT login, generic model configuration)
python scripts/api_batch.py start --batch main_gpt --harness codex --codex-auth chatgpt --codex-catalog generic --jail \
    --model gpt-6-astra --effort high --tasks $(grep -v '^#' sets/leaf40.txt) --k 3 --concurrency <cores> --video
# Codex with DeepSeek's Responses endpoint (DeepSeek V4.1 Flash in the paper; DEEPSEEK_API_KEY)
python scripts/api_batch.py start --batch main_ds --harness codex --codex-provider deepseek --codex-catalog generic --jail \
    --model deepseek-v4.1-flash --effort high --tasks $(grep -v '^#' sets/leaf40.txt) --k 3 --concurrency <cores> --video

python scripts/api_batch.py status --batch main_opus
python scripts/api_batch.py retry  --batch main_opus     # re-run failed / stopped runs (rate limits, quota)
```

Smoke test first (one instance, one attempt): `--tasks l1_height_bias:3000 --k 1 --memfree none --concurrency 1`.
Without root, leave out `--jail` (the CLI then runs on the host, still with a one-time home and a whitelisted
environment); this differs from the paper's setup only in process isolation.

Protocol (the `api_batch.py` defaults): per instance one history run, one agent with up to k attempts. Under
`--hide-k` its README announces one attempt and more are offered only after a failure, so attempt 1 is byte-identical
to a fresh single-attempt agent. With `--memfree followup`, a failed attempt 1 is followed by fresh single-attempt
agents without memory, up to k attempts in all: the memory-free pass@k. Tasks marked `†` in `TASKS.md` keep the
disturbed scene between attempts and have no memory-free retries (102 of the 120 instances reset).

### 4.5 Score

```bash
python scripts/outcomes.py --batch main_opus [--batch ...] [--json main_opus.json]
```

prints every instance's outcome and a summary in the format of the paper's main table: CS (clean first-attempt
success), IR (first-attempt success after an error event, i.e. in-attempt recovery), XR (cross-attempt recovery),
F (failure), A@1 = CS + IR, A@3 = A@1 + XR with Wilson 95% intervals, and the history gain (A@3 minus memory-free
pass@3, paired over the instances that reset). A@1, A@3, XR, F and the history gain are computed exactly as in the
paper (checked against the paper's run logs). The classification is fully automatic: an error event is a trap firing or a
loss / restoration of an achieved stage logged by the task, and first successes of tasks that log no error events are
reported as `S?`. Any run can also be reviewed by hand from its logs (`trajectory.jsonl`, `events.jsonl`, the agent
transcript and the optional video) to settle an `S?` case or check a label.

`python scripts/api_batch.py table --batch <batch>` gives a per-task view with token totals, and
`python scripts/la_report.py --batch <batch>` a per-run table (outcomes, tool use, tokens).

Outputs per run (`runs/api/<batch>/<run>/`): `events.jsonl` (server log: every command, every attempt's judged
outcome and internal measurements), `first_message.txt`, `harness.json` (CLI version, preflight, audit, token
totals), `contract.json`, `trajectory.jsonl` (the harness's event stream in a common format), `mcp_transcript.jsonl`,
`rollout.mp4` (`--video`), `server.log`.

## 5. Running with model APIs directly

`scripts/api_player.py` gives a model the same three tools through the provider's own API (no CLI):

```bash
python scripts/api_batch.py start --batch main_api --provider <openai|anthropic|gemini|chat> --model <model-name> \
    --effort high --tasks $(grep -v '^#' sets/leaf40.txt) --k 3 --concurrency <cores>
```

Keys go into `.env` (see `.env.example`); `--provider chat` takes any OpenAI-compatible endpoint
(`LFF_CHAT_BASE_URL`, `LFF_CHAT_API_KEY`). When a gateway routes one model name to several upstream channels, check
that it does not add its own system prompt: a one-line prompt should cost only ~10-20 input tokens. Score with
`scripts/outcomes.py` as above.

A single session by hand (debugging):

```bash
LFF_STYLE=la bash scripts/start_robot_session.sh l5_slide_to_target 3000 full F1 9800 direct 3 manual rgb 1
# prints SANDBOX=<workspace> and LOG=<log dir>; then one of
python scripts/api_player.py  --session <LOG>/session.json --provider openai --model <model-name> --style la
python scripts/harness_run.py --session <LOG>/session.json --harness claude_code_full --model claude-opus-5-5 --effort high
```

## 6. Evaluating VLA / WAM policies

Visuomotor policies (VLA, WAM) act directly instead of through the agents' robot commands. The scenes, instances,
per-attempt budgets, attempt transitions and success judgement are the same as for agents; only the action interface
changes:

- every replan the evaluator sends two 256 x 256 RGB images (agentview and wrist, upright), the 8-D proprioceptive
  state (grasp-point position, axis-angle orientation, two finger joints) and the verbatim task instruction;
- the policy returns a chunk of 7-D actions (end-effector position and rotation deltas plus gripper, in [-1, 1]),
  executed by the same 20 Hz operational-space controller that underlies the agents' `move_eef`; the first
  `--replan` actions of each chunk are executed before the next request;
- an attempt ends when the agents' simulated-time budget is used up or the arm has been idle for 5 s; up to k = 3
  attempts with the benchmark's reset rules and no feedback between attempts.

The observation has the layout of the agent replay dataset used for fine-tuning, so a policy trained on it needs no
adapter. Policy servers speak the openpi websocket protocol (msgpack over a websocket; the exact message format is
in the docstring of `scripts/example_policy_server.py`), so openpi's `scripts/serve_policy.py` and servers written in
that style plug in directly. `policy_servers/` holds the adapters (fine-tuning changes and server) of the paper's four
learned policies, pi0.5, FastWAM, DM0.5-MEM and OpenWAM-alpha, as patches against their public upstream code
(`policy_servers/README.md`).

```bash
# model-free example server (also the skeleton for your own policy), then the evaluation
python scripts/example_policy_server.py --port 18000 --policy hold &
python scripts/vla_eval.py run --policy ws://127.0.0.1:18000 --set sets/vla_heldout.txt --k 3 \
    --out results/vla/<run> --model-name <name> [--shard i/n] [--replan 5] [--send-step] [--video]
python scripts/vla_eval.py report results/vla/<run>      # succ@1..k overall, without L1, per cause and per task
```

- `sets/vla_heldout.txt`: the held-out instance (third evaluation seed) of each of the 34 single-cause tasks. The
  paper's Table 1 reports the 31 L2-L5 instances: an L1 task's hidden offset is applied inside `move_eef`, which
  direct actions bypass, so `report` also prints the numbers without L1. `sets/vla_train.txt`: the 68 training
  instances (first two seeds), for the training-instance column of the ablations.
- `--replan`: actions executed per chunk (the paper: 5 for pi0.5, 10 for DM0.5-MEM, FastWAM and OpenWAM-alpha).
- `--send-step` adds `lff/attempt_step` (control steps since the attempt began) to every observation, so a policy with
  frame history (DM0.5-MEM in the paper) can clear it at each new attempt.
- `--shard i/n` splits the sessions over processes; a session with a `summary.json` is skipped, so reruns resume.
- Outputs per session (`<out>/<task>_s<seed>/`): `summary.json`, `events.jsonl` (every attempt's outcome, end reason,
  steps, inference latency; plus the first time a forked success check saw the goal reached), `rollout.mp4`.

## 7. The agent interface

The agent never sees the simulator, the task code or the hidden variables. Per episode the robot server creates a
workspace with a `README.md` (task instruction, attempt rules, budgets, command reference) and writes the camera
images into it. The agent has three tools:

- `robot`: robot commands (`move_eef x y z yaw gripper speed`, `observe`, `status`, `finish`), executed by the server;
- `shell`: a command in the workspace inside the isolated shell (no network, robot server unreachable, host data
  hidden), e.g. to process images with its own Python code;
- `view_images`: look at image files in the workspace.

Perception is RGB only by default (agentview + wrist camera, 512 x 512). Each attempt has three limits:
- robot commands: 40 for most short tasks, more for long-horizon ones (`agent_max_steps` in the task file, up to
  500);
- simulated motion time: 3 s per allowed command;
- tool calls: 100 per attempt, counting `robot`, `shell` and `view_images` together. When the 100th call returns,
  the attempt is finished automatically and the agent is told why.

All three limits are listed in the agent's README under "Budget (per attempt)", as in the paper's runs. On the 17
long-horizon tasks whose command budget exceeds 100, the tool-call limit is the one that binds: an agent that looks
at the images after every command reaches 100 tool calls after about 50 robot commands. In the paper's runs it ended
34% of the attempts on these tasks, after a median of 54 robot commands, and 8% of the attempts on the other tasks.
`api_batch.py start --max-tool-calls N` changes the limit; results with another value are not comparable with the
paper's.

After each attempt the agent gets the feedback level's message (F1, the default: "Attempt succeeded." /
"Attempt failed.").

The paper's main results use the defaults (F1, no `--arm`). Two switches of `api_batch.py start` give the higher
rungs of the supplementary material's feedback ladder: `--feedback F2` (the measured error) and `--arm hplus` (the
hidden cause stated in the instruction; texts in `lffbench/arm_specs/`).

## 8. Layout

| path | content |
|---|---|
| `lffbench/tasks/` | one file per task (`lh_pantry_relatch.py` is a shared base for `lh_breakfast_service`, not a task) |
| `lffbench/{envs,objects,bddl,skills,task_base}.py` | LIBERO environment wrapper, generated objects, BDDL, motion primitives, task base class |
| `lffbench/agent/robot_server.py` | robot server: simulator, hidden variables, attempts, success judgement, agent workspace and README |
| `lffbench/agent/` (other files) | command execution, camera model, conversation structures, image encoding, logging, metrics; `backends/`: model APIs |
| `lffbench/harnesses/` | Claude Code / Codex adapters (isolation, preflight, pins, resume), the reference-driver adapter, contract, trajectories |
| `lffbench/arm_specs/` | H+ (reveal) and Fix texts of the feedback ladder |
| `lffbench/vla.py` | VLA / WAM evaluation: observation, action execution, attempts, websocket policy client |
| `scripts/` | `api_batch.py` (batches), `harness_run.py` (one CLI run), `mcp_robot_server.py`, `tool_gateway.py`, `model_gateway.py`, `api_player.py`, `outcomes.py`, `vla_eval.py`, `example_policy_server.py`, `validate.py`, `check_setup.py`, ... |
| `client/` | small HTTP client of the episode's tool gateway, used by the MCP server |
| `jail/` | the agent's isolated shell; the jail for the CLI process itself (`setup_harness_jail.sh`, `--jail`, used in the paper) |
| `policy_servers/` | reference adapters for pi0.5, FastWAM, DM0.5-MEM and OpenWAM-alpha: patches against their public upstream code, data tools, READMEs |
| `tests/harness_selfcheck/` | offline self-check of the Claude Code / Codex adapters against fake model APIs; writes pins |
| `setup/` | `install.sh`, `requirements.txt` (direct dependencies), `requirements.lock.txt` (validated versions, used as constraints) |
| `assets/` | figures used in this README |
| `sets/` | `leaf40.txt` (the 40 tasks with their 3 evaluation seeds each), `vla_heldout.txt` / `vla_train.txt` (VLA / WAM instances), `examples.txt` (extra instances outside the evaluation set), `causes.json` |

Seeds: 1000-1999 were used for development and validation; the evaluation seeds (3000+) are the first seeds at which
the scripted naive policy fails and the oracle succeeds on attempt 1.

## 9. Licenses

The code in this repository is released under the MIT license (`LICENSE`). It builds on LIBERO (MIT), robosuite
(MIT) and MuJoCo (Apache 2.0); LIBERO and its assets are downloaded from the upstream repository by
`setup/install.sh` and are not redistributed here. Claude Code and Codex are installed separately under their own
terms.

## 📝 Citation

If you use LEAF, please cite (the arXiv identifier will be added once the paper is posted):

```bibtex
@article{xie2026leaf,
  title   = {{LEAF}: Do Agent-as-Policy Robots Notice and Fix Their Own Failures?},
  author  = {Xie, Yuxiang and Zhang, Chenyu and Fang, Ho-Jui and Lu, Enqiao and Huang, Yu-Chiao and Ding, Xuanting
             and Fang, Jiaxin and Jing, Junqi and Sheng, Pingyue and Wan, Weikang and Gao, Yuxiang and Xu, Mengdi},
  year    = {2026}
}
```

## 🏫 Affiliations

<p align="center"><img src="assets/affiliations.png" width="70%"></p>

