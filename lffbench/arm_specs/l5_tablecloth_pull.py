"""Feedback-ladder texts (reveal / fix) for l5_tablecloth_pull.

Hidden variable: mu, the cube's friction (cube-board and cube-table contacts; apply_instance() sets it on every reset,
oracle_params() bisects the pull speed with it).

Physics (measured): the cube's displacement toward the robot grows with mu and shrinks with the pull speed
up to ~0.8 m/s (0.8 and 1.0 m/s give identical results: the controller saturates). The naive policy yanks at 0.6 m/s.
Every original instance lands SHORT of the band (cube forward of it, err -1.6 .. -3.5 cm): the lesson is "pull
slower".

  reveal states the cube's friction coefficient (the only fact that differs between instances).
"""

HIDDEN_KEYS = ("mu",)

def reveal(inst):
    return (f"The red cube's friction coefficient (against the board and against the table) is about "
            f"{float(inst['mu']):.3f}.")


def fix(inst, params):
    """Ladder Fix rung: one pull of 25 cm at the oracle speed (bisection with the true mu), as
    l5_tablecloth_pull.execute; move_eef speed = Skills.move_to speed."""
    v = float(params["speed"])
    return (f"A way to succeed: pull at the right speed. Grasp the black handle (jaws closing across its 4 cm width), "
            f"then in one move_eef command pull the board straight towards the robot by 25 cm at speed {v:.2f}; then "
            f"open the gripper and lift. The cube then lands in the green band.")
