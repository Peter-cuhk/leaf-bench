"""Feedback-ladder texts (reveal / fix) for lh_tidy_stack.

Hidden variable: inst["soft_colour"] -- the empty soft carton among the four boxes (None in benign instances).
reveal  says which box is soft and how much it carries; not where to put it.
fix     the oracle's order (lh_tidy_stack.oracle_params: rigid boxes first, the soft box last, then the cup).
"""
HIDDEN_KEYS = ("soft_colour",)


def reveal(inst):
    return (f"The {inst['soft_colour']} box is an empty, soft carton. It carries one thing, but gives way as soon as a "
            f"second thing rests above it, and everything above it slides off the pile.")


def fix(inst, params):
    return (f"A way to succeed: stack the other three boxes first, put the {inst['soft_colour']} box on top of them last, "
            f"and stand the cup on it. It then carries only the cup.")
