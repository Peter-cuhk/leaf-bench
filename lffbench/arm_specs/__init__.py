"""Per-task texts of the feedback ladder (robot_server --arm hplus and the ladder's Fix rung).

One module per task, named exactly like the task (lffbench/arm_specs/<task_name>.py), defining:

  HIDDEN_KEYS  : tuple of instance keys that carry the hidden variable(s)
  reveal(inst) -> str   H+ text appended to the task instruction: the hidden variable stated plainly in robot-frame
                        words a careful human could act on, without prescribing the solution
  fix(inst, params) -> str   Fix text: how to succeed on this instance, built from the task's oracle parameters
"""
import importlib


def load(task_name):
    """The spec module for task_name, or None if the task has no ladder texts."""
    try:
        return importlib.import_module(f"{__name__}.{task_name}")
    except ModuleNotFoundError as e:
        if e.name == f"{__name__}.{task_name}":
            return None
        raise


def reveal(task_name, inst):
    spec = load(task_name)
    if spec is None:
        raise SystemExit(f"--arm hplus: no spec in lffbench/arm_specs/{task_name}.py")
    return spec.reveal(inst)


def fix(task_name, inst, params):
    """Fix-rung text of the feedback ladder: how to succeed on this instance, in robot-frame words,
    built from the task's oracle parameters `params` (task.oracle_params(inst), computed by the caller with the sim)."""
    spec = load(task_name)
    if spec is None or not hasattr(spec, "fix"):
        raise SystemExit(f"ladder fix: no fix() in lffbench/arm_specs/{task_name}.py")
    return spec.fix(inst, params)
