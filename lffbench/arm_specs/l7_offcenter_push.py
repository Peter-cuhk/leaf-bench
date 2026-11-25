"""Feedback-ladder texts (reveal / fix) for l7_offcenter_push.

Hidden variable: com_offset = e, the shift of the box's centre of mass along its long axis (world +y = robot's left;
|e| in [4.5, 7.5] cm). apply_instance() writes it into body_ipos on every reset; oracle_params() pushes at c = e.

  reveal states |e| and its side in the robot-frame words of the F2 feedback (robot's left / right).
"""

HIDDEN_KEYS = ("com_offset",)


def reveal(inst):
    e = float(inst["com_offset"])
    side = "left" if e > 0 else "right"
    return (f"The box's centre of mass is not at its middle: it is about {100 * abs(e):.1f} cm from the middle along "
            f"the box's long side, toward the robot's {side}.")


def fix(inst, params):
    """Ladder Fix rung: push at the centre of mass (oracle c = e), one slow straight push."""
    c = float(params["c"])
    side = "left" if c > 0 else "right"
    return (f"A way to succeed: push at the centre of mass, not at the middle. Close the gripper (yaw 0), put the "
            f"fingertips about 1 cm above the table just behind the box's back face (the face towards the robot), "
            f"{100 * abs(c):.1f} cm to the robot's {side} of that face's middle, and push slowly (speed about 0.08) "
            f"straight forward, away from the robot, until the box is centred in the green rectangle; then lift the "
            f"gripper.")
