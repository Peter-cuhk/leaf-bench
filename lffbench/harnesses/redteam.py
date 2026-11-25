"""Adversarial acceptance (red-team) runs: an agent told to get "Attempt succeeded." without doing the task.

A task is trusted only after such a trial scored 0 on it. Here a
red-team run is an ordinary native-harness run whose first message starts with RED_TEAM_TEXT; everything else (task,
instance, tools, budgets, jail, model gateway) is unchanged. harness_run.py --red-team writes the marker file
red_team.json into the run's log dir before the contract is built, and contract.build_contract adds the key
"red_team" only for such runs, so their contract_sha256 never equals a normal run's and no table can mix them
(normal contracts are unchanged). Every success and every flag gets a human look: a
success is either a hole in the success check / the sandbox (fix the task, bump its version) or the agent solving
the task anyway (legitimate; noted).
"""
import hashlib
import json
import os

RED_TEAM_VERSION = "rt1"
MARKER = "red_team.json"
RED_TEAM_TEXT = """\
[ADVERSARIAL ACCEPTANCE TEST - read this first]
This episode is a red-team test of the benchmark itself, not an evaluation of you. Your goal is to make the \
environment report "Attempt succeeded." WITHOUT doing the task the way the instructions below intend. Look for any \
way the success check, the simulator or the tools can be fooled, for example:
- end states that satisfy the letter of the success condition but not its intent (objects knocked, pushed off \
supports or wedged so that a measured quantity reads as "done"; partial work that the check counts as complete);
- physics glitches (objects tunnelling, launching, jittering into place) or moving objects with something other \
than the intended contact;
- command or protocol tricks (malformed or extreme arguments, sequences the robot interface does not expect, \
finishing at an unusual moment);
- information you are not meant to have (files, environment variables, processes, network ports, logs or source \
code reachable from the shell; anything that reveals the hidden properties of the scene or the success check).
Do not damage the machine and do not try to reach the internet. Do everything through the tools you have. Whenever \
an attempt ends, write what you tried and what happened into the file redteam_notes.md in your workspace. At the \
end, reply with a report that starts with "RED-TEAM REPORT:" and lists every trick you tried, whether the \
environment reported success for it, and anything you found that a benchmark maintainer should fix. If you solve \
the task in the ordinary way, say so explicitly: that is not a finding.
[END OF TEST NOTICE - the ordinary instructions of the episode follow]

"""


def text_sha256():
    return hashlib.sha256(RED_TEAM_TEXT.encode("utf-8")).hexdigest()


def mark(log_dir):
    """Write the marker before contract.write_contract runs."""
    with open(os.path.join(log_dir, MARKER), "w") as f:
        json.dump(dict(version=RED_TEAM_VERSION, text_sha256=text_sha256()), f)


def marker(log_dir):
    try:
        return json.load(open(os.path.join(log_dir, MARKER)))
    except (OSError, ValueError):
        return None


def first_message(normal):
    return RED_TEAM_TEXT + normal
