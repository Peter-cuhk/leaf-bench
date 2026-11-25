"""Feedback-ladder texts (reveal / fix) for l4_fit_container.

Hidden variable: inst["cap"] -- clear (unrendered) bumper caps on both ends of the phone, 0.8-0.9 cm each, so the
phone is 1.6-1.8 cm longer than it looks. The prior picks the box with the most visible room to spare ("snug"),
which is too short for the capped phone; only the "fit" box is long enough.

reveal  The cap length, in cm, per end and in total.
"""
HIDDEN_KEYS = ("cap",)


def reveal(inst):
    c = 100 * inst["cap"]
    return (f"The phone has clear bumper caps on both of its short ends that do not show in the camera images; "
            f"each cap adds about {c:.1f} cm, so the phone is about {2 * c:.1f} cm longer than it looks.")


def _where(inst, j):
    """robot-frame position words of box j in the 2 x 3 grid (rows along x, columns along y)"""
    xs = sorted({round(float(b["xy"][0]), 2) for b in inst["boxes"]} | {round(float(inst["phone_xy"][0]), 2)})
    x, y = (float(v) for v in inst["boxes"][j]["xy"])
    row = "in the row nearer to the robot" if abs(x - xs[0]) < abs(x - xs[-1]) else "in the row farther from the robot"
    col = "on the robot's left" if y > 0.1 else ("on the robot's right" if y < -0.1 else "in the middle")
    return f"{row}, {col}"


def fix(inst, params):
    """Ladder Fix rung: the fitting box (oracle box = inst['fit']), long side along the box's long side."""
    j = int(params["box"])
    return (f"A way to succeed: the phone fits only into the box {_where(inst, j)} (the one with the most length to "
            f"spare; it looks tight across, but the phone's width fits). Pick the phone up, turn it so that its long "
            f"side lines up with that box's long side, and lower it flat into the middle of that box before you "
            f"release it.")
