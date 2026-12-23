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

<p>
<a href="https://arxiv.org/abs/2611.36670"><img alt="arXiv" src="https://img.shields.io/badge/arXiv-2611.36670-b31b1b?style=flat-square&labelColor=64748b" height="22"/></a>&nbsp;
<a href="https://peter-cuhk.github.io/LEAF/"><img alt="Project page" src="https://img.shields.io/badge/Project-Page-4c8c4a?style=flat-square&labelColor=64748b" height="22"/></a>&nbsp;
<a href="https://huggingface.co/datasets/COCOMatrix/LEAF-Bench"><img alt="Dataset" src="https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-LEAF--Bench-475569?style=flat-square&labelColor=64748b" height="22"/></a>&nbsp;
<a href="LICENSE"><img alt="License MIT" src="https://img.shields.io/badge/License-MIT-475569?style=flat-square&labelColor=64748b" height="22"/></a>
</p>

</div>

<p align="center"><img src="assets/teaser.jpg" width="95%"></p>

An agent controls a simulated robot arm through three MCP tools (`robot`, `shell`, `view_images`) and gets up to three
attempts per task. Every task hides a trap that repeating the first strategy does not solve. LEAF measures whether the
agent succeeds at once, repairs its error within the attempt, or changes its approach after a failure.

This repository contains the 40 tasks, the robot interface, the evaluation of Codex, Claude Code and model APIs, and the
evaluation of VLA / WAM policies.

## Install

Linux x86_64 with `git` and [`uv`](https://docs.astral.sh/uv/). No GPU needed. Root is used once, for the sandbox.

```bash
git clone https://github.com/Peter-cuhk/leaf-bench && cd leaf-bench
sudo apt install libosmesa6              # CPU rendering
bash setup/install.sh                    # Python environment and LIBERO, about 2.5 GB
sudo bash jail/setup_jail.sh             # sandbox of the agent's shell
sudo bash jail/setup_harness_jail.sh     # sandbox of the Codex / Claude Code process
source run_env.sh                        # in every new shell
python scripts/check_setup.py            # every line must say [ok]
```

## Evaluate an agent

With Codex and a ChatGPT subscription:

```bash
npm install -g @openai/codex && codex login      # skip if already installed and logged in

# try one task with one attempt
python scripts/api_batch.py start --batch smoke --harness codex --model gpt-6.1-sol --effort high --jail \
    --tasks l1_height_bias:3000 --k 1 --memfree none --concurrency 1
python scripts/api_batch.py status --batch smoke
python scripts/outcomes.py --batch smoke

# full benchmark: 40 tasks x 3 instances, up to 3 attempts each
python scripts/api_batch.py start --batch full --harness codex --model gpt-6.1-sol --effort high --jail \
    --tasks $(grep -v '^#' sets/leaf40.txt) --k 3 --concurrency 4
python scripts/api_batch.py retry --batch full   # continue after a rate limit
python scripts/outcomes.py --batch full          # A@1, A@3, CS / IR / XR / F
```

The full benchmark uses several million tokens per instance, mostly cached input.

For Claude Code, use `--harness claude_code_full --model claude-opus-5-5` with a token from `claude setup-token`. Model
APIs, other providers and the exact CLI versions of the paper are covered in [docs/USAGE.md](docs/USAGE.md).

## Evaluate a VLA / WAM policy

Serve the policy with the websocket protocol described in `scripts/example_policy_server.py`, then:

```bash
python scripts/vla_eval.py run --policy ws://127.0.0.1:18000 --set sets/vla_heldout.txt --k 3 --out results/vla/my_policy
python scripts/vla_eval.py report results/vla/my_policy
```

[`policy_servers/`](policy_servers/) has the adapters for π0.5, FastWAM, DM0.5-MEM and OpenWAM-α.

## Tasks

| Level | Failure cause | Tasks |
|:--|:--|--:|
| L1 | Execution offset | 3 |
| L2 | State restoration | 10 |
| L3 | Infeasible strategy | 4 |
| L4 | Misjudged geometry | 5 |
| L5 | Misjudged physics | 12 |
| L6 | Long-horizon, three chained causes | 6 |

[TASKS.md](TASKS.md) lists every task with its trap, instruction and seeds.

<p align="center"><img src="assets/task_grid.jpg" width="95%"></p>

## Results

Agents: 120 instances, high reasoning effort, no robot harness. VLA / WAM: 31 held-out L2–L5 instances. A@1 and A@3 are
the success rates within one and three attempts; the L1–L5 columns are A@1.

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

<details>
<summary>How agents succeed: clean, repaired, recovered</summary>

CS: clean first-attempt success. IR: first-attempt success after repairing an error. XR: success on a later attempt.
F: no success.

| Agent | CS (%) | IR (%) | XR (%) | F (%) |
|:--|--:|--:|--:|--:|
| **GPT-6 Astra** | 6.7 | 43.3 | 36.7 | 13.3 |
| GPT-6.1-Sol | 5.0 | 42.5 | 27.5 | 25.0 |
| Opus 5.5 | 15.0 | 32.5 | 35.0 | 17.5 |
| Sonnet 5.5 | 3.3 | 23.3 | 27.5 | 45.8 |
| DeepSeek V4.1 Flash | 0.0 | 7.5 | 16.7 | 75.8 |
| GPT-5.6-Sol | 0.0 | 7.5 | 12.5 | 80.0 |

</details>

<details>
<summary>Robot harnesses and agent harnesses</summary>

Robot harnesses, with gpt-6.1-sol in Codex. They are not part of this repository.

| Robot harness | A@1 (%) | A@3 (%) | Tokens / run | Subgoal restoration (%) ↑ | False completion claims (%) ↓ |
|:--|--:|--:|--:|--:|--:|
| None (direct) | 47.5 | 75.0 | 5.0M | 25 | 22 |
| RPent | 48.3 | 84.2 | 3.6M | 33 | 28 |
| SenseNova-RoboRSI | 45.8 | 75.8 | 5.2M | 25 | 22 |
| EmbodiedEvo | 49.2 | 79.2 | 5.3M | 50 | 28 |
| **LEAF-Lite** (ours) | **52.5** | **90.0** | **3.5M** | **60** | **14** |

Agent harnesses, without a robot harness.

| Model | Agent harness | A@1 (%) | A@3 (%) | Tokens / run |
|:--|:--|--:|--:|--:|
| DeepSeek V4.1 Flash | Codex | 7.5 | 24.2 | 23.3M |
| | Claude Code | 7.5 | 25.0 | 19.4M |
| | DeepSeek Harness | 7.5 | 24.2 | 32.5M |
| Sonnet 5.5 | Codex | 25.0 | 51.7 | 7.5M |
| | Claude Code | 26.7 | 54.2 | 6.4M |
| | DeepSeek Harness | 24.2 | 49.2 | 7.3M |

</details>

<details>
<summary>History against memory-free retries</summary>

<p align="center"><img src="assets/history_curves.jpg" width="60%"></p>

Cumulative success after one, two and three attempts. Wide, light bars: the agent keeps its history. Narrow, dark bars: a
fresh agent for each retry.

</details>

## Replay dataset

[COCOMatrix/LEAF-Bench](https://huggingface.co/datasets/COCOMatrix/LEAF-Bench) has 3,303 trajectories (1,043 successful,
2,260 failed; 6.45M control steps, 89.6 hours) in LeRobot format: two camera views, robot state, actions, attempt
outcomes and the agents' reasoning traces.

## License

The code is released under the [MIT license](LICENSE). The patches in `policy_servers/` keep the licenses of their
upstream projects. See [docs/USAGE.md](docs/USAGE.md#9-licenses) for third-party components.

## Citation

```bibtex
@article{xie2026leaf,
  title   = {{LEAF}: Do Agent-as-Policy Robots Notice and Fix Their Own Failures?},
  author  = {Xie, Yuxiang and Zhang, Chenyu and Fang, Ho-Jui and Lu, Enqiao and Huang, Yu-Chiao and Ding, Xuanting
             and Fang, Jiaxin and Jing, Junqi and Sheng, Pingyue and Wan, Weikang and Gao, Yuxiang and Xu, Mengdi},
  journal = {arXiv preprint arXiv:2611.36670},
  year    = {2026}
}
```
