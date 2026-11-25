"""Feedback-ladder texts (reveal / fix) for l5_slide_to_target.

Hidden variable: mu, the cube-table sliding friction (apply_instance() sets it on every reset; oracle_params() bisects
the strike speed with it). The layout (cube_xy, target_dist) is kept.

  reveal states the friction coefficient only.
"""

HIDDEN_KEYS = ("mu",)

def reveal(inst):
    return f"The red cube's sliding friction coefficient on the table is about {float(inst['mu']):.3f}."


def fix(inst, params):
    """Ladder Fix rung: one strike at the oracle speed (bisection with the true mu), 22 cm run-up, stopping
    1.5 cm past the cube's near face -- as l5_slide.execute; move_eef speed = Skills.move_to speed."""
    v = float(params["speed"])
    return (f"A way to succeed: one straight strike at the right speed. Close the gripper (yaw 0), put the fingertips "
            f"just above the table (grasp point about 2 cm above the tabletop) 22 cm behind the cube's centre, on the "
            f"robot's side and in line with the cube and the target, then in one move_eef command move straight "
            f"forward at speed {v:.2f} to a point 1.5 cm past where the cube's near face was (0.5 cm short of its "
            f"centre), and lift the gripper. The cube then slides into the target zone.")
