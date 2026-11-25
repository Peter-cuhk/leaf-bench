"""Feedback-ladder texts (reveal / fix) for l3_under_table_tool.

Hidden variable: inst["pane_side"] -- the y side of the low glass table that is closed by an invisible clear acrylic
panel (+1 = robot's left, -1 = right; sampled as -side, i.e. the side away from the stick, where the bin stands).
apply_instance turns on the collision of the panel whose side equals pane_side (inst.get("pane_side", -side)); a
value matching neither side (0) leaves both panels off.

reveal  Which side is closed, in the words of the task's F2 feedback.
"""
HIDDEN_KEYS = ("pane_side",)


def _pane_side(inst):
    return int(inst.get("pane_side", -inst["side"]))


def reveal(inst):
    ps = _pane_side(inst)
    lr = "the robot's left" if ps > 0 else "the robot's right"
    return (f"A clear acrylic panel, invisible in the camera images, closes the side of the low glass table on {lr} "
            f"(between its two legs, from the tabletop up to the glass); nothing can pass under the table edge on that "
            f"side.")


def fix(inst, params):
    """Ladder Fix rung: oracle mode front -- push the cube out of the low table's front side with the stick."""
    return ("A way to succeed: do not push the cube out on the panel's side. Pick the stick up, turn it in the air so "
            "that it points forward (away from the robot), put it down on the table behind the low table (on the "
            "robot's side), in line with the cube. Grasp it again near its handle end and slide it straight forward "
            "under the glass top so that its head pushes the cube out of the low table's front side (the side away "
            "from the robot). Then pull the stick back, put it down, grasp the cube and put it into the bin.")
