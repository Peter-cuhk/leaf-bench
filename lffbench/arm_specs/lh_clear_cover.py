"""Feedback-ladder texts (reveal / fix) for lh_clear_cover.

Hidden variable: inst["cover"] -- which box carries the nearly invisible clear lid (None in uncovered instances).
reveal  says which box is covered and what the lid does to a released cube; not how to deal with it.
fix     the oracle's edge push (lh_clear_cover.remove_cover) in move_eef words; params["z_push"] = grasp-point height of
        that push in the eef_pos frame, params["push_len"] = length of the sweep.
"""
HIDDEN_KEYS = ("cover",)


def reveal(inst):
    return (f"The {inst['cover']} box is covered by a loose, nearly invisible clear lid lying on its walls, 8 mm thick. "
            f"A cube released over that box stops on the lid at rim height; it is not in the box.")


def fix(inst, params):
    return (f"A way to succeed: first push the lid off the {inst['cover']} box. Close the gripper, keep yaw 0 and bring "
            f"the grasp point to height {params['z_push']:.3f} (the third value of eef_pos), so that the fingertips are "
            f"level with the lid's edge, 3 cm outside the edge of the lid that faces the other box. Then in one move_eef "
            f"command sweep {params['push_len'] * 100:.0f} cm straight along the line between the two boxes, away from "
            f"the other box, at speed 0.06, and lift. The lid is then off. Put each cube into the box of its colour, and "
            f"check from the side view that no cube rests at rim height.")
