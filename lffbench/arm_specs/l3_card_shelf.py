"""Feedback-ladder texts (reveal / fix) for l3_card_shelf.

Hidden variable: which end of the (symmetric-looking) card holds the 8 g weight. The centre of mass is compiled into
the card's MJCF along its local +x, so the heavy end is chosen purely by `card_yaw` (heavy end direction = yaw);
`heavy_near` / `heavy_edge` are bookkeeping only (nothing in reset / outcome / policies reads them), kept consistent.

reveal: which shelf edge the heavy end points to, in the F2 feedback's edge words.
"""

HIDDEN_KEYS = ("card_yaw", "heavy_near", "heavy_edge")

OPPOSITE = {"forward": "backward", "backward": "forward", "left": "right", "right": "left"}
GLOSS = {"forward": "away from the robot", "backward": "towards the robot", "left": "on the robot's left",
         "right": "on the robot's right"}


def reveal(inst):
    e = inst["heavy_edge"]
    return (f"The card is not uniform: 8 g of its 10 g are a weight hidden in the end that points towards the shelf's "
            f"{e} edge ({GLOSS[e]}), so its centre of mass is 2.8 cm from the card's middle towards that end.")


def fix(inst, params):
    """Ladder Fix rung: slide the light end out (two strokes to 2 and 3 cm), grasp the overhang, bin."""
    light = OPPOSITE[inst["heavy_edge"]]
    return (f"A way to succeed: slide the light end out, not the heavy one. The light end is the one pointing towards "
            f"the shelf's {light} edge ({GLOSS[light]}). With the gripper closed, press the fingertips lightly on the "
            f"middle of the card and drag it slowly (speed about 0.08) along its long side towards that edge, in two "
            f"strokes: first until that end sticks out about 2 cm beyond the edge, look, then until it sticks out "
            f"about 3 cm. Then open the gripper, grasp the part that sticks out about 2 cm beyond the edge, at the "
            f"card's height, lift it and drop the card into the bin.")
