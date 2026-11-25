"""Feedback-ladder texts (reveal / fix) for l2_turntable_restore.

Hidden variable: inst["q0"], the turntable's start angle (rad, + = counter-clockwise seen from above). It is the only
thing the agent has to remember: the main task forces a large turn of the disc (to bring the butter out from under the
shelf), after which nothing in the scene shows the start angle. apply_instance() places the disc at q0 and puts the
butter at disc-frame angle theta (so its world azimuth is theta + q0) on every reset, and reset_instance() records the
start angle from the simulator, so overriding "q0" alone is enough.

reveal -> the start angle stated as the direction the yellow stripe points (seen from above), in robot-centric words
          (forward = away from the robot, counter-clockwise as in the F2 feedback).
"""
import numpy as np

HIDDEN_KEYS = ("q0",)

STRIPE_ANG = np.pi  # disc-frame angle of the yellow stripe (l2_turntable.STRIPE_ANG)


def _wrap(a):
    return float((a + np.pi) % (2 * np.pi) - np.pi)


def _compass(deg):
    names = ("forward", "forward-left", "left", "backward-left", "backward", "backward-right", "right", "forward-right")
    return names[int(np.floor(((deg % 360) + 22.5) / 45.0)) % 8]


def reveal(inst):
    az = np.degrees(_wrap(float(inst["q0"]) + STRIPE_ANG))
    side = "counter-clockwise" if az >= 0 else "clockwise"
    return (f"Note: at the start, seen from above, the yellow stripe on the turntable points out from the turntable's "
            f"centre {abs(az):.0f} deg {side} from straight forward (roughly {_compass(az)}); that is the angle the "
            f"turntable is at now.")


def fix(inst, params):
    """Ladder Fix rung: the oracle turns the disc back to the saved start angle after the butter is out."""
    az = np.degrees(_wrap(float(inst["q0"]) + STRIPE_ANG))
    side = "counter-clockwise" if az >= 0 else "clockwise"
    return (f"A way to succeed: after the butter is in the basket, turn the turntable back to its start angle before "
            f"you finish. At the start, seen from above, the yellow stripe pointed {abs(az):.0f} deg {side} from "
            f"straight forward (roughly {_compass(az)}). Grasp a red peg and move the gripper along the rim to turn "
            f"the disc until the stripe points that way again (within 15 deg), then release the peg and finish.")
