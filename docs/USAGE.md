# LEAF usage reference

Installation and a first run are in the [README](../README.md). All commands run from the repository root after
`source run_env.sh`.

## 1. Requirements

- Linux x86_64 with unprivileged user namespaces, `git`, `uv` and OSMesa (`libosmesa6`).
- Root once, to install the sandboxes under `/opt/lffjail`.
- About 2.5 GB of disk and one CPU core per concurrent run.

## 2. Install

See the README. API keys and paths go into `.env` (copy `.env.example`).

| symptom | fix |
|---|---|
| `jail runs` fails with `uid_map` / `Operation not permitted` | Ubuntu >= 23.10 restricts unprivileged user namespaces: `sudo sysctl -w kernel.apparmor_restrict_unprivileged_userns=0` |
| `libOSMesa.so` not found | `sudo apt install libosmesa6` |
| you prefer EGL on an NVIDIA GPU | `export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl` before `source run_env.sh` (only OSMesa was validated) |
| certificate errors from an API | add `SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt` to `.env` |

Machine-specific settings go into an optional `env.local.sh` next to `run_env.sh`: `LFF_VENV`, `LIBERO_CONFIG_PATH`,
`LFF_EXTRA_PYTHONPATH` (LIBERO source directory), `LFF_SANDBOX_ROOT` (agent workspaces, default `/tmp/robotlab`),
`LFF_CLAUDE_BIN`, `LFF_CODEX_BIN`.

## 3. Tasks without a model

Set `OMP_NUM_THREADS=1` when you run several simulators in parallel.

```bash
# scripted reference policies on the evaluation seeds: the oracle (knows the hidden variable) should succeed on
# attempt 1, the naive policy (acts on the visible prior) should fail
python scripts/validate.py --task l7_offcenter_push --seeds 3000,3001,3002 --kinds oracle,naive --k 1

# headroom curves on development seeds (1000+): succ@1..k of oracle / naive / adaptive (learns from F2 feedback) / blind
python scripts/validate.py --task l5_slide_to_target --n 20 --k 5
```

Each task file defines the scene, the instance sampler, the success judgement, the feedback and the scripted policies.

## 4. Codex and Claude Code

The agent's only tools are `robot`, `shell` and `view_images`, served over MCP. Every run gets empty one-time HOME and
config directories and a whitelisted environment, so your own settings, memory, instruction files and plugins do not reach
the agent. With `--jail` (used in the paper) the CLI also runs in a sandbox that hides the host file system; it needs
`jail/setup_harness_jail.sh`.

### 4.1 CLI versions

`claude` / `codex` are taken from `PATH`, or from `LFF_CLAUDE_BIN` / `LFF_CODEX_BIN`. Other versions than the paper's
work too: Codex 0.180.0 was tested in real runs, Claude Code 2.1.336 in the offline self-check.

The paper used Codex 0.163.0 (GPT and DeepSeek models), Claude Code 2.1.267 (Sonnet 5.5) and Claude Code 2.1.299
(Opus 5.5). `bash setup/install_codex.sh` installs that Codex release into `third_party/codex/` and leaves your own `codex`
alone.

### 4.2 Authenticate

| harness | default | alternative |
|---|---|---|
| `claude_code_full` | `--claude-auth oauth`: a Claude subscription. Run `claude setup-token` and put `LFF_CLAUDE_OAUTH_TOKEN=<token>` into a file named by `LFF_CLAUDE_OAUTH_FILE` (or export `LFF_CLAUDE_OAUTH_TOKEN`) | `--claude-auth apikey`: `ANTHROPIC_API_KEY` (optional `LFF_ANTHROPIC_BASE_URL`) |
| `codex` | `--codex-auth chatgpt`: a ChatGPT subscription. Run `codex login`; the adapter copies `auth.json` from `LFF_CODEX_AUTH_HOME` (or `CODEX_HOME`, default `~/.codex`) into each run's one-time home | `--codex-auth apikey`: `OPENAI_API_KEY` (optional `LFF_OPENAI_BASE_URL`); `--codex-provider deepseek` (`DEEPSEEK_API_KEY`) or `opencode` for those Responses endpoints |

A ChatGPT login that Codex has not refreshed for eight days is refused: use Codex once, or run `codex login` again.

### 4.3 Checks before a run

Before every run the adapter starts the CLI once against a local fake model server and inspects the first request. It
refuses the launch if the model would get other tools than the benchmark's three and a few harmless built-ins that cannot be
switched off. For the CLI binaries of the paper, the system prompt, tools and parameters must also match the hashes in
`lffbench/harnesses/pins/`. `--require-pin` refuses versions without such a hash.

The optional self-check tests isolation, budgets and cleanup with the real CLI and a fake model API, at no cost:

```bash
python tests/harness_selfcheck/selfcheck.py --out /tmp/lff_selfcheck --adapters codex --codex-auth chatgpt \
    --codex-model gpt-6.1-sol:high          # Claude Code: --adapters claude_code_full --claude-auth oauth
```

`--write-pins` stores the hash of your version if every check passes.

### 4.4 Run the benchmark

The settings of the paper: 40 tasks x 3 instances, 3 attempts, success / failure feedback, RGB only, plus memory-free
retries.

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

Each instance has one history run: one agent with up to k attempts. It is told about further attempts only after a
failure. If attempt 1 fails, `--memfree followup` (the default) also starts fresh agents without memory, up to k attempts in
all. Tasks marked `†` in `TASKS.md` keep the disturbed scene between attempts and have no memory-free retries.

### 4.5 Score

```bash
python scripts/outcomes.py --batch main_opus [--batch ...] [--json main_opus.json]
```

This prints the outcome of every instance and a summary:

- CS: clean first-attempt success. IR: first-attempt success after an error event. XR: success on a later attempt.
  F: failure. A@1 = CS + IR, A@3 = A@1 + XR, with Wilson 95% intervals.
- History gain: A@3 minus the success of the memory-free retries, on the instances whose scene resets.
- `S?`: a first-attempt success in a task that logs no error events, so CS and IR cannot be told apart automatically. The
  paper settled these by reviewing the logs. A@1, A@3, XR and F are not affected.

`python scripts/api_batch.py table --batch <batch>` gives a per-task view with token totals, and
`python scripts/la_report.py --batch <batch>` a per-run table (outcomes, tool use, tokens).

Outputs per run, in `runs/api/<batch>/<run>/`: `events.jsonl` (commands and judged outcomes), `trajectory.jsonl` (the
agent's messages and tool calls), `harness.json` (CLI version, checks, tokens), `first_message.txt`, `server.log` and, with
`--video`, `rollout.mp4`.

## 5. Model APIs

The same three tools through a provider's own API, without a CLI:

```bash
python scripts/api_batch.py start --batch main_api --provider <openai|anthropic|gemini|chat> --model <model-name> \
    --effort high --tasks $(grep -v '^#' sets/leaf40.txt) --k 3 --concurrency <cores>
```

Keys go into `.env` (see `.env.example`); `--provider chat` takes any OpenAI-compatible endpoint
(`LFF_CHAT_BASE_URL`, `LFF_CHAT_API_KEY`). Score with `scripts/outcomes.py` as above.

A single session by hand (debugging):

```bash
LFF_STYLE=la bash scripts/start_robot_session.sh l5_slide_to_target 3000 full F1 9800 direct 3 manual rgb 1
# prints SANDBOX=<workspace> and LOG=<log dir>; then one of
python scripts/api_player.py  --session <LOG>/session.json --provider openai --model <model-name> --style la
python scripts/harness_run.py --session <LOG>/session.json --harness claude_code_full --model claude-opus-5-5 --effort high
```

## 6. VLA / WAM policies

Scenes, instances, budgets and judgement are the same as for agents. Only the action interface differs:

- at every replan the evaluator sends two 256 x 256 RGB images (agentview and wrist, upright), the 8-D proprioceptive
  state (grasp-point position, axis-angle orientation, two finger joints) and the verbatim task instruction;
- the policy returns a chunk of 7-D actions (end-effector position and rotation deltas plus gripper, in [-1, 1]),
  executed by the same 20 Hz operational-space controller that underlies the agents' `move_eef`; the first
  `--replan` actions of each chunk are executed before the next request;
- an attempt ends when the agents' simulated-time budget is used up or the arm has been idle for 5 s; up to k = 3
  attempts with the benchmark's reset rules and no feedback between attempts.

Policy servers speak the openpi websocket protocol; the message format is in `scripts/example_policy_server.py`. The
observation has the layout of the replay dataset. [`policy_servers/`](../policy_servers/) has the adapters of the paper's four
policies.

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

`api_batch.py start --max-tool-calls N` changes the last limit; such results are not comparable with the paper's.

After each attempt the agent gets the feedback level's message (F1, the default: "Attempt succeeded." /
"Attempt failed.").

Two switches of `api_batch.py start` give the higher levels of the paper's feedback ladder: `--feedback F2` (the measured
error) and `--arm hplus` (the hidden cause stated in the instruction).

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
| `jail/` | the agent's isolated shell; the jail for the CLI process itself (`setup_harness_jail.sh`, `--jail`) |
| `policy_servers/` | reference adapters for pi0.5, FastWAM, DM0.5-MEM and OpenWAM-alpha: patches against their public upstream code, data tools, READMEs |
| `tests/harness_selfcheck/` | offline self-check of the Claude Code / Codex adapters against fake model APIs; writes pins |
| `setup/` | `install.sh`, `requirements.txt` (direct dependencies), `requirements.lock.txt` (validated versions, used as constraints) |
| `sets/` | `leaf40.txt` (the 40 tasks with their 3 evaluation seeds each), `vla_heldout.txt` / `vla_train.txt` (VLA / WAM instances), `examples.txt` (extra instances outside the evaluation set), `causes.json` |

Seeds: 1000-1999 were used for development and validation; the evaluation seeds (3000+) are the first seeds at which
the scripted naive policy fails and the oracle succeeds on attempt 1.

## 9. Licenses

The code in this repository is released under the MIT license (`LICENSE`). It builds on LIBERO (MIT), robosuite
(MIT) and MuJoCo (Apache 2.0); LIBERO and its assets are downloaded from the upstream repository by
`setup/install.sh` and are not redistributed here. Claude Code and Codex are installed separately under their own
terms. `lffbench/harnesses/codex_catalogs/generic_0.163.0.json` contains the generic system prompt of the Codex CLI
(Apache 2.0, OpenAI). The patches in `policy_servers/` modify third-party code and keep the license of the files they
modify (Apache 2.0, MIT for FastWAM; see each README there), not the MIT license of this repository.
