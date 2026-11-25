"""Feedback-ladder texts (reveal / fix) for l3_wall_flush.

Hidden variable: inst["gap"] -- the box-wall gap, 0-3 mm (below camera resolution), far less than the ~1.2 cm a
finger needs, so the wall-side finger lands on the wall top. sample_instance caches the wall position derived from it
(wall_x = box_x + side * (wall half thickness + box half width + gap)).

reveal  The gap, and on which side of the box the wall is, in the task's F2 frame words.
"""
BOX_HALF_X, BOX_HALF_Y, WALL_HALF_T = 0.03, 0.08, 0.015
HIDDEN_KEYS = ("gap",)


def reveal(inst):
    side = "far side (away from the robot)" if inst["side"] > 0 else "near side (toward the robot)"
    return (f"The long box is pressed against the wall on its {side} along its whole length: the gap between box "
            f"and wall is only about {max(100 * inst['gap'], 0.1):.1f} cm.")


def fix(inst, params):
    """Ladder Fix rung: push the box along the wall past its nearer end (oracle end, margin 4.5 cm), then
    grasp across the width and place."""
    end, margin = int(params["end"]), float(params["margin"])
    wy, hl, by = float(inst["wall_xy"][1]), float(inst["wall_hl"]), float(inst["box_xy"][1])
    wall_end = wy + hl if end > 0 else wy - hl
    dist = max(0.0, end * (wall_end + end * margin - by))
    side, other = ("left", "right") if end > 0 else ("right", "left")
    return (f"A way to succeed: first get the box away from the wall, then grasp it. With the gripper closed and the "
            f"fingertips about 1 cm above the table, push on the box's end face on the robot's {other} side and slide "
            f"the box slowly (speed about 0.08) along the wall towards the robot's {side}, about {100 * dist:.0f} cm, "
            f"until the whole box is past the end of the wall (its centre about {100 * margin:.1f} cm beyond the "
            f"wall's end). Then lift, open the gripper, grasp the box across its 6 cm width and put it on the plate.")
