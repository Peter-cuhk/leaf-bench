"""Feedback-ladder texts (reveal / fix) for l7_key_turn.

Hidden variable: inst["direction"], the way the key opens the lock ("CCW" or "CW", seen from above). apply_instance()
derives the joint range and outcome()/check_unlock()/oracle_params() derive the open sign from it on every reset, so
overriding "direction" alone is enough (nothing is cached at sampling time).

The scripted prior (naive) turns counterclockwise, so the trap exists only on CW locks -- all evaluation instances are CW.

reveal -> states which way the key turns and that the other way stops after ~3 deg (the words "clockwise",
          "counterclockwise", "seen from above" are those of the task's F2 feedback).
"""

HIDDEN_KEYS = ("direction",)


def reveal(inst):
    ok, other = (("counterclockwise", "clockwise") if inst["direction"] == "CCW" else ("clockwise", "counterclockwise"))
    return (f"Note: this lock opens only when the key is turned {ok} (seen from above); turned {other} the key moves "
            f"about 3 degrees and then hits a hard stop.")
