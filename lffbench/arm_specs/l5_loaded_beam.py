"""Feedback-ladder texts (reveal / fix) for l5_loaded_beam.

Hidden variable: the bar's centre of mass `com_offset` (m along the bar from its middle, + = the robot's left end),
set at reset by l5_slippery_lift.set_hidden_weight (body_ipos + inertia + envs.refit_bounds, so a changed value is
honoured). `com_total` (bar + both blocks) is derived from it in sample_instance and read by oracle_params, so it is
overridden together. Mass, friction and layout stay as sampled.

reveal: the hidden weight's side and the bar's centre of mass in cm (plus the bar's mass in g), in the F2 words.
"""
HIDDEN_KEYS = ("com_offset", "com_total")


def reveal(inst):
    e = float(inst["com_offset"])
    side = "left" if e > 0 else "right"
    return (f"The bar is not uniform: a heavy weight is hidden inside it towards its {side} end (the robot's {side}). "
            f"The bar weighs {1000 * inst['mass']:.0f} g and its centre of mass is {100 * abs(e):.1f} cm to the "
            f"{side} of its middle.")


def fix(inst, params):
    """Ladder Fix rung: grasp at the combined centre of mass (oracle along = com_total), lift 15 cm at 0.1."""
    a = float(params["along"])
    side = "left" if a > 0 else "right"
    return (f"A way to succeed: grasp the bar at its balance point, not at its middle. Open the gripper, turn it so "
            f"the jaws close across the bar's 4 cm width, come down over the point {100 * abs(a):.1f} cm to the "
            f"robot's {side} of the bar's middle (the centre of mass of the bar and the two blocks) until the "
            f"fingers are at the bar's mid-height, close the gripper and lift straight up about 15 cm slowly (speed "
            f"about 0.1). Held there, the bar stays level and both blocks stay on it.")
