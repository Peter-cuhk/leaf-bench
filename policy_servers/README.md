# Reference adapters for learned policies

Each directory holds the changes that fine-tune one of the paper's learned policies on the benchmark's replay data
and serve it to `scripts/vla_eval.py`, as a patch against the policy's public upstream code. They are references for writing a server for your own model: the evaluator only needs the websocket protocol described in
`scripts/example_policy_server.py`.

| policy | upstream (public) | base commit | license | `vla_eval.py` flags |
|---|---|---|---|---|
| pi0.5 (`pi05/`) | https://github.com/Physical-Intelligence/openpi | `15a9616a00943ada6c20a0f158e3adb39df2ccac` | Apache-2.0 | `--replan 5` |
| FastWAM (`fastwam/`) | https://github.com/XPolicyLab/XPolicyLab (`policy/FastWAM/FastWAM`) | `5d0be1499634d3176258c8f2e31f5fe816497b0a` | Apache-2.0 (FastWAM: MIT) | `--replan 10` |
| DM0.5-MEM (`dm05_mem/`) | https://github.com/dexmal/opendm | `03f799120d425ead51d9482bb1da950b6dabade9` | Apache-2.0 | `--replan 10 --send-step` |
| OpenWAM-alpha (`openwam/`) | https://github.com/KraHsu/OpenWAM | `782e3133f674449e2986754cfc5f7c4e204835a2` | Apache-2.0 | `--replan 10` |

Apply a patch with `git clone <upstream> && cd <repo> && git checkout <commit> && git apply <path>/lff.patch`.
Each directory's README gives the data preparation, the fine-tuning settings of the paper's checkpoint, the serve command
and the evaluation command. Hard-coded locations of the original setup are replaced by environment variables listed
there. The fine-tuned weights and the replay training data are not part of this release; the adapters let you train on
your own data and serve your own checkpoint, or serve any other policy that speaks the same protocol.

Evaluation of any of them (A@1 / A@3 on the 31 held-out L2-L5 instances, as in the paper's Table 1):

```bash
python scripts/vla_eval.py run --policy ws://HOST:PORT --set sets/vla_heldout.txt --k 3 --replan <n> [--send-step] \
    --out results/vla/<name>
python scripts/vla_eval.py report results/vla/<name>
```
