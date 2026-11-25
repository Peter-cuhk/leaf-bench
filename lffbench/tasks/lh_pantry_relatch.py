"""LH pantry_relatch: breakfast prep. Take the bread out of a hinged pantry box and put it on the plate, then put the
butter into the (now empty) box and close it.

This module is not registered as a standalone task: it provides the PantryRelatch base class and the scene pieces
reused by lh_breakfast_service.

Mechanism (distinct from lh_lid_box / lh_shelf_droop / lh_false_bottom_lid): the box's closing catch is not a
static per-instance draw, it is a counter of how many times the box has already been closed in this attempt. A weak
spring (`OPEN_BIAS`) constantly nudges the lid open; a catch (`qfrc_applied`, same idiom as lh_shelf_droop's bracket)
counters it near the closed angle. The FIRST close always holds (LATCH0 beats the spring) even with a quick swing-and
-release. After one full open/close cycle the catch's holding strength is reduced (`DECAY`); a second quick-release
close is no longer enough and the lid creeps back open by itself during the mandatory settle window, with nothing
else touching it. The fix is not "close it again the same way" (that decays again); it is a firm press-and-hold
(`dwell`) at the closed angle before letting go, which engages a separate, non-decaying friction seat
(`SEAT_LATCH`) regardless of cycle count.

Geometry/skills are reused unmodified from lh_lid_box.py (box_lid_xml, LidSkills): only the hinge's spring/latch
torques and the Python cycle counter are new.
"""
import numpy as np

from .. import envs
from ..bddl import write_bddl
from ..objects import box_xml, register_generated
from ..task_base import LFFTask, register_task
from .lh_lid_box import (BOX_D, BOX_W, WALL_H, WALL_T, FLOOR_T, LID_T, LID_MASS, IN_X, IN_Y, HINGE_DAMP, box_lid_xml,
                         LidSkills)

G = 9.81
BOX = "box_1"
BOX_MODEL = "lff_pantry_box"

BREAD_HALF = (0.032, 0.022, 0.011)  # 6.4 x 4.4 x 2.2 cm flat loaf, fits the 3.2 cm interior height
BUTTER_HALF = (0.013, 0.013, 0.013)  # 2.6 cm cube
BREAD_DENS, BUTTER_DENS = 400.0, 600.0

# ---------------------------------------------------------------- latch-fatigue mechanism
CLOSE_DEG = 4.0          # lid angle (deg) counted as "closed" for the final judge
BAND_DEG = 100.0         # angle range (deg) over which gravity is cancelled and the open bias/catch act (wide, so
#                          an unlatched lid drifts smoothly all the way open instead of sticking at a cutoff edge)
OPEN_BIAS = 0.05         # N*m: net torque pushing the lid open within the band, once gravity is cancelled
LATCH0 = 0.14            # N*m: catch strength on the FIRST close (always beats OPEN_BIAS)
DECAY = 0.30             # catch strength multiplier from the SECOND close on, if not seated
SEAT_LATCH = 0.18        # N*m: non-decaying strength if the close was seated (dwell-pressed)
DWELL_MIN = 20           # control steps (closed, knob held, no further motion) needed to seat a close
EXTRA_DAMP = 0.12        # N*m*s/rad added to the hinge dof so an unlatched drift takes a few seconds, not instant
GRAVITY_LEVER = BOX_D / 2  # lid's centre of mass offset from the hinge (box_lid_xml convention)
T_GRAV0 = LID_MASS * G * GRAVITY_LEVER

SETTLE_MIN, SETTLE_MAX = 300, 600  # 15-30 s simulated, same convention as lh_shelf_droop


def _fb(v):
    return f"{100 * abs(v):.1f} cm {'forward' if v > 0 else 'backward'}"


def _lr(v):
    return f"{100 * abs(v):.1f} cm to the {'left' if v > 0 else 'right'}"


class RelatchSkills(LidSkills):
    """LidSkills plus a dwell counter: control steps spent holding the knob still at the closed angle while latched.
    `monitor_step` (run every control step via LidSkills._act, before this class's own _act resets the counter)
    reads it at the instant the gripper opens near the closed angle to decide whether this close is 'seated'."""

    def __init__(self, env, task, recorder=None):
        super().__init__(env, task, recorder=recorder)
        self.dwell = 0

    def _act(self, dpos, drot, grip):
        super()._act(dpos, drot, grip)  # LidSkills._act calls self.task.monitor_step() before returning here
        if self.latched:
            # the agent (or scripted policy) is actively holding the knob: never let the artificial drift fight
            # that grasp (it caused the knob to wander off mid-regrasp during prototyping).
            self.task.drift_active = False
            if self.task.lid_deg() < CLOSE_DEG:
                self.dwell += 1
            else:
                self.dwell = 0
        else:
            self.dwell = 0


# Not registered: lh_pantry_relatch is not in the 40-task set; this module only provides the shared scene
# pieces and the PantryRelatch base class used by lh_breakfast_service.
class PantryRelatch(LFFTask):
    name = "lh_pantry_relatch"
    level = "L2"
    category = "state_restoration"
    capabilities = ("Perceive", "Reason", "Plan", "Restore")
    protocol = "cross"
    max_attempts = 5
    agent_max_steps = 130
    instruction = ("Open the lid of the wooden pantry box (lift it by the black knob) and take the bread out; put it "
                   "on the plate. Then open the box again, put the butter inside it, and close the lid. At the end "
                   "the bread must be on the plate, the butter inside the box, the lid closed, the gripper open and "
                   "clear, and the scene still.")
    instruction_indirect = ("Lift the lid of the flat wooden case by its black ball knob and take out the little "
                            "loaf; set it on the round plate. Then open the case again, put the small pale cube "
                            "inside it, and shut the lid. Finish with the loaf on the plate, the cube inside the "
                            "case, the lid down, the gripper open, and nothing moving.")
    agent_object_names = ["bread (small loaf)", "butter (small pale cube)", "wooden pantry box", "lid knob", "plate"]

    # ------------------------------------------------------------ scene
    def make_bddl(self):
        box = register_generated("LffPantryBox", box_lid_xml(BOX_MODEL), free=False)
        bread = register_generated("LffPantryBread", box_xml("lff_pantry_bread", BREAD_HALF, (0.74, 0.52, 0.22, 1.0),
                                                              density=BREAD_DENS, friction=(0.7, 0.005, 0.0001)))
        butter = register_generated("LffPantryButter", box_xml("lff_pantry_butter", BUTTER_HALF, (0.95, 0.92, 0.70, 1.0),
                                                                density=BUTTER_DENS, friction=(0.5, 0.005, 0.0001)))
        objs = [("bread_1", bread, "bread_region", (-0.31, -0.01, -0.29, 0.01)),
                ("butter_1", butter, "butter_region", (-0.31, 0.24, -0.29, 0.26)),
                ("plate_1", "plate", "plate_region", (0.02, -0.26, 0.04, -0.24))]
        fx = [(BOX, box, "box_region", (-0.18, -0.01, -0.16, 0.01))]
        return write_bddl(self.name, "take the bread out, put it on the plate, put the butter in the box, close it",
                          objs, fx)

    def __init__(self, cam_res=None):
        super().__init__(cam_res)
        m = self.env.sim.model
        pre = f"{BOX}_{BOX_MODEL}"
        self.jid = m.joint_name2id(pre + "_hinge")
        self.qa = int(m.jnt_qposadr[self.jid])
        self.dof = int(m.jnt_dofadr[self.jid])
        self.box_bid = m.body_name2id(self.env.fixtures_dict[BOX].root_body)
        self.knob_geom_name = pre + "_knob"
        self.knob_geom_names = [pre + "_knob", pre + "_stem"]
        self.knob_gid = m.geom_name2id(self.knob_geom_name)
        sim = self.env.sim
        if not getattr(sim, "_lhpr_wrapped", False):
            orig = sim.step

            def step(*a, **k):
                orig(*a, **k)
                t = getattr(sim, "_lhpr_task", None)
                if t is not None:
                    t._bracket()

            sim.step = step
            sim._lhpr_wrapped = True
        sim._lhpr_task = self
        self.inst = None
        self.mon = None
        self.active_latch = LATCH0
        self.closes_done = 0
        self.drift_active = False

    def sample_instance(self, seed):
        rng = np.random.default_rng(seed)
        bx, by = float(rng.uniform(-0.19, -0.15)), float(rng.uniform(-0.03, 0.03))
        plate_xy = [float(rng.uniform(0.0, 0.06)), float(rng.uniform(-0.27, -0.23))]
        bread_xy = [bx + float(rng.uniform(-0.01, 0.01)), by + float(rng.uniform(-0.01, 0.01))]
        butter_xy = [float(rng.uniform(-0.32, -0.28)), float(rng.uniform(0.22, 0.28))]
        return dict(seed=int(seed), box_xy=[bx, by], plate_xy=plate_xy, bread_xy=bread_xy, butter_xy=butter_xy,
                    bread_yaw=float(rng.uniform(-0.2, 0.2)), latch=True)

    def apply_instance(self, inst):
        self.inst = inst
        m, d = self.env.sim.model, self.env.sim.data
        bx, by = inst["box_xy"]
        m.body_pos[self.box_bid] = [bx, by, envs.TABLE_Z]
        m.body_quat[self.box_bid] = [1.0, 0.0, 0.0, 0.0]
        m.jnt_range[self.jid] = [0.0, np.radians(150.0)]
        d.qpos[self.qa] = 0.0
        d.qvel[self.dof] = 0.0
        d.qfrc_applied[self.dof] = 0.0
        m.dof_damping[self.dof] = HINGE_DAMP + EXTRA_DAMP  # absolute, not cumulative across repeated resets
        self._move_keep_orientation("plate_1", inst["plate_xy"])
        envs.set_obj_pose(self.env, "bread_1", [bx, by, envs.TABLE_Z + FLOOR_T + BREAD_HALF[2] + 0.001],
                          yaw=inst["bread_yaw"])
        envs.set_obj_pose(self.env, "butter_1", [*inst["butter_xy"], envs.TABLE_Z + BUTTER_HALF[2] + 0.0005])
        self.closes_done = 0
        self.active_latch = LATCH0
        self.drift_active = False

    def _move_keep_orientation(self, name, xy, clearance=0.002):
        qa, da = envs.free_joint_addr(self.env, name)
        d = self.env.sim.data
        d.qpos[qa:qa + 2] = xy
        d.qvel[da:da + 6] = 0.0
        self.env.sim.forward()
        d.qpos[qa + 2] -= envs.obj_min_z(self.env, name) - (envs.TABLE_Z + clearance)
        self.env.sim.forward()

    def reset_instance(self, inst, recorder=None):
        self.env.reset()
        self.apply_instance(inst)
        self.env.sim.forward()
        envs.settle(self.env, 10)
        self.mon = dict(events=[], lid_open_max=0.0, armed=False)
        self.sk = RelatchSkills(self.env, self, recorder=recorder)
        return self.sk

    # ------------------------------------------------------------ latch physics
    def lid_q(self):
        return float(self.env.sim.data.qpos[self.qa])

    def lid_deg(self):
        return float(np.degrees(self.lid_q()))

    def knob_xyz(self):
        return self.env.sim.data.geom_xpos[self.knob_gid].copy()

    def hinge_xz(self):
        return self.inst["box_xy"][0] + BOX_D / 2, envs.TABLE_Z + WALL_H

    def _bracket(self):
        """Every MuJoCo substep. Only active between a just-finished, under-latched close and the next time the
        agent actually grasps the knob again (self.drift_active, cleared the instant the knob is latched -- see
        RelatchSkills._act): within BAND_DEG of closed, cancel gravity's closing pull and add a small constant
        opening bias, net positive because the catch is too weak (self.active_latch < OPEN_BIAS whenever
        drift_active is set True in the first place). A held-firmly close needs no artificial force at all: plain
        gravity already keeps box_lid_xml's lid shut on its own, same as lh_lid_box."""
        d = self.env.sim.data
        if not self.inst.get("latch", True) or not self.drift_active:
            d.qfrc_applied[self.dof] = 0.0  # never leave a stale value applied once the drift is no longer armed
            return
        th = float(d.qpos[self.qa])
        # the closed rest angle overshoots the joint limit by a hair (contact softness), so the lower edge of the
        # band must tolerate a small negative theta -- a strict "th >= 0" guard left qfrc_applied permanently 0 at
        # the resting pose and the catch never engaged at all (measured during prototyping).
        if np.radians(-3.0) <= th < np.radians(BAND_DEG):
            grav = T_GRAV0 * max(np.cos(th), 0.0)
            d.qfrc_applied[self.dof] = grav + OPEN_BIAS - self.active_latch
        else:
            d.qfrc_applied[self.dof] = 0.0

    def _register_close(self, seated):
        """Called once a close-then-release is detected. Decides the catch strength that will apply to THIS closed
        state from now on (until the lid is reopened and closed again), and whether the artificial drift-open force
        is armed (only when the catch is too weak to hold on its own)."""
        if self.closes_done == 0:
            self.active_latch = LATCH0
        elif seated:
            self.active_latch = SEAT_LATCH
        else:
            self.active_latch = LATCH0 * DECAY
        self.closes_done += 1
        self.drift_active = self.active_latch < OPEN_BIAS
        self.mon["events"].append(dict(ev="closed", n=self.closes_done, seated=bool(seated),
                                       active_latch=round(self.active_latch, 4), drift_armed=self.drift_active))

    def monitor_step(self):
        """Runs every control step (via LidSkills._act, for the scripted policies below and for a real agent's own
        move_to/set_gripper calls alike). One-shot edge detector: 'armed' once the lid has been meaningfully open
        (> 20 deg); the first step afterwards where it is back near closed AND the gripper is open counts as a
        close event, scored seated/unseated from the dwell counter at that exact instant (before RelatchSkills._act
        resets it for this same step -- see the call order note there)."""
        mon = self.mon
        if mon is None:
            return
        q = self.lid_deg()
        mon["lid_open_max"] = max(mon["lid_open_max"], q)
        if q > 20.0:
            mon["armed"] = True
        if mon.get("armed") and q <= CLOSE_DEG and self.sk.grip < 0:
            mon["armed"] = False
            self._register_close(self.sk.dwell >= DWELL_MIN)

    # ------------------------------------------------------------ predicates
    def held(self, name):
        return bool(self.env._check_grasp(gripper=self.env.robots[0].gripper, object_geoms=self.env.objects_dict[name]))

    def bread_on_plate(self):
        p = envs.obj_pos(self.env, "bread_1")
        d = np.linalg.norm(p[:2] - np.asarray(self.inst["plate_xy"]))
        return bool(d < 0.05 and p[2] < envs.TABLE_Z + 0.06 and not self.held("bread_1"))

    def butter_in_box(self):
        p = envs.obj_pos(self.env, "butter_1")
        rel = p[:2] - np.asarray(self.inst["box_xy"])
        return bool(abs(rel[0]) <= IN_X - 0.004 and abs(rel[1]) <= IN_Y - 0.004 and p[2] < envs.TABLE_Z + WALL_H
                    and not self.held("butter_1"))

    def lid_closed(self):
        return self.lid_q() <= np.radians(CLOSE_DEG)

    def stage_values(self):
        return dict(bread_on_plate=self.bread_on_plate(), butter_in_box=self.butter_in_box(), lid_closed=self.lid_closed())

    # ------------------------------------------------------------ scripted primitives
    def pick_place(self, name, dest_xy, z_rel, z_carry=0.14, dest_yaw=0.0):
        sk = self.sk
        Z = envs.TABLE_Z
        p = envs.obj_pos(self.env, name)
        zg = p[2] - Z
        sk.set_gripper(False, steps=8)
        sk.move_to([p[0], p[1], Z + max(z_carry, zg + 0.06)], yaw=0.0)
        sk.move_to([p[0], p[1], Z + zg], tol=0.003)
        sk.set_gripper(True, steps=15)
        sk.move_to([p[0], p[1], Z + z_carry], speed=0.3)
        self.monitor_step()
        if not self.held(name):
            sk.set_gripper(False, steps=8)
            return False
        sk.move_to([dest_xy[0], dest_xy[1], Z + z_carry], yaw=dest_yaw)
        sk.move_to([dest_xy[0], dest_xy[1], Z + z_rel], tol=0.003)
        sk.set_gripper(False, steps=12)
        sk.move_to([dest_xy[0], dest_xy[1], Z + z_carry])
        self.monitor_step()
        return True

    def take_bread(self):
        return self.pick_place("bread_1", self.inst["plate_xy"], BREAD_HALF[2] + 0.004)

    def put_butter(self):
        # placed closer to the hinge side and off to one side of the box centre, clear of where the far (knob) end
        # of the lid sweeps most when re-opened for a repair (measured during prototyping: a butter cube resting
        # under the box centre was occasionally grazed by that swing).
        bx, by = self.inst["box_xy"]
        target = [bx + 0.6 * IN_X, by + 0.5 * IN_Y]
        return self.pick_place("butter_1", target, FLOOR_T + BUTTER_HALF[2] + 0.006, z_carry=0.12)

    def _grasp_knob(self):
        sk = self.sk
        k = self.knob_xyz()
        sk.set_gripper(False, steps=8)
        sk.move_to([k[0], k[1], k[2] + 0.08], yaw=0.0)
        sk.move_to([k[0], k[1], k[2]], tol=0.003)
        sk.set_gripper(True, steps=15)
        return k

    def open_lid(self, back=0.03, up=0.16):
        sk = self.sk
        k = self._grasp_knob()
        hx, hz = self.hinge_xz()
        sk.move_to([k[0], k[1], k[2] + 0.10])
        sk.move_to([hx + back, k[1], hz + up])
        sk.set_gripper(False, steps=10)
        e = sk.eef_pos()
        sk.move_to([e[0] - 0.03, e[1], e[2] + 0.06])
        sk.hold(20)
        self.monitor_step()

    def close_lid(self, dwell=False):
        """grasp the knob, carry it down the hinge's arc to the closed angle (the compliant knob-hold mechanism
        clamps the physical joint limit at 0 deg, so a target far past closed just drives it fully shut); if dwell,
        hold there (gripper still closed on the knob) for DWELL_MIN+ steps before releasing (seats the friction
        catch); otherwise release immediately."""
        sk = self.sk
        k = self._grasp_knob()
        hx, hz = self.hinge_xz()
        sk.move_to([k[0], k[1], k[2] + 0.10])
        far_x = hx - (BOX_D + 0.20)
        low_z = envs.TABLE_Z + 0.02
        for _ in range(4):
            if self.lid_deg() <= CLOSE_DEG:
                break
            sk.move_to([far_x, sk.eef_pos()[1], low_z], tol=0.01, max_steps=150)
        if dwell:
            sk.hold(DWELL_MIN + 8)
        sk.set_gripper(False, steps=10)
        e = sk.eef_pos()
        sk.move_to([e[0], e[1], e[2] + 0.06])
        sk.hold(20)
        self.monitor_step()

    # ------------------------------------------------------------ outcome
    def _static(self):
        d = self.env.sim.data
        for name in ("bread_1", "butter_1"):
            _, da = envs.free_joint_addr(self.env, name)
            if np.linalg.norm(d.qvel[da:da + 3]) > 0.02 or np.linalg.norm(d.qvel[da + 3:da + 6]) > 0.5:
                return False
        return abs(float(d.qvel[self.dof])) < 0.2

    def outcome(self, inst):
        sk = self.sk
        n = 0
        while n < SETTLE_MAX:
            sk.hold(10)
            n += 10
            if n >= SETTLE_MIN and self._static():
                break
        vals = self.stage_values()
        held = [n for n in ("bread_1", "butter_1") if self.held(n)]
        static = self._static()
        success = bool(all(vals.values()) and static and not held)
        if success:
            failure = None
            detail = "Bread is on the plate, butter is in the box, and the lid is closed."
        else:
            failure = ("bread" if not vals["bread_on_plate"] else "butter" if not vals["butter_in_box"] else
                       "lid_open" if not vals["lid_closed"] else "held" if held else "not_static")
            parts = []
            if not vals["bread_on_plate"]:
                p = envs.obj_pos(self.env, "bread_1")
                rel = p[:2] - np.asarray(inst["plate_xy"])
                parts.append("The bread is still held." if self.held("bread_1") else
                             f"The bread is not on the plate: {_fb(rel[0])} and {_lr(rel[1])} of the plate's centre.")
            if not vals["butter_in_box"]:
                p = envs.obj_pos(self.env, "butter_1")
                rel = p[:2] - np.asarray(inst["box_xy"])
                parts.append("The butter is still held." if self.held("butter_1") else
                             f"The butter is not in the box: {_fb(rel[0])} and {_lr(rel[1])} of the box's centre.")
            if not vals["lid_closed"]:
                parts.append(f"The lid is not closed (open {self.lid_deg():.0f} degrees). It had been closed "
                             f"{self.closes_done} time(s) in this attempt; it did not stay shut on its own.")
            if held:
                parts.append(f"Still held: {', '.join(held)}.")
            if not static and all(vals.values()):
                parts.append("Something was still moving.")
            detail = " ".join(parts)
        return dict(success=success, failure=failure, stages=vals, static=bool(static), held=held,
                   lid_final_deg=round(self.lid_deg(), 1), lid_open_max=round(self.mon["lid_open_max"], 1),
                   closes_done=self.closes_done, active_latch=round(self.active_latch, 4),
                   events=list(self.mon["events"]), detail=detail)

    # ------------------------------------------------------------ execution + scripted policies
    def execute(self, inst, params):
        self.open_lid()
        if not self.take_bread():
            return
        self.close_lid(dwell=params.get("dwell1", False))
        self.open_lid()
        if not self.put_butter():
            return
        self.close_lid(dwell=params.get("dwell2", False))
        if params.get("check", False):
            # look back before finishing: wait long enough (same order as the final settle window) for an
            # under-latched close to reveal itself, then fix it with a firm dwell close if it did -- a genuine
            # same-attempt recovery, not just a cross-attempt change of technique.
            n = 0
            while n < SETTLE_MIN and self.lid_closed():
                self.sk.hold(10)
                n += 10
            if not self.lid_closed():
                self.open_lid()
                self.close_lid(dwell=True)
        self.sk.hold(5)

    def default_params(self, inst):
        return dict(dwell1=False, dwell2=False, check=False)

    def oracle_params(self, inst):
        return dict(dwell1=False, dwell2=True, check=False)

    def adapt_params(self, inst, history):
        """From attempt 2 on (if attempt 1's own same-attempt check-and-repair somehow still fell short): close
        every time with a firm dwell from the start, and keep checking before finishing."""
        return dict(dwell1=True, dwell2=True, check=True)

    def blind_params(self, inst, attempt, rng):
        return dict(dwell1=False, dwell2=bool(rng.random() < 0.5), check=False)

    def run_scripted(self, kind, inst, k=None, seed=0, on_attempt=None):
        k = k or self.max_attempts
        rng = np.random.default_rng(seed)
        history = []
        for a in range(k):
            self.reset_instance(inst)
            if kind == "oracle":
                params = self.oracle_params(inst)
            elif kind == "naive":
                params = self.default_params(inst)
            elif kind == "adaptive":
                # attempt 1: naive technique plus a final look-back-and-repair (genuine same-attempt recovery);
                # only if that still were not enough would later attempts switch technique from the start.
                params = (dict(self.default_params(inst), check=True) if a == 0
                         else self.adapt_params(inst, history))
            elif kind == "blind":
                params = self.default_params(inst) if a == 0 else self.blind_params(inst, a, rng)
            else:
                raise ValueError(kind)
            self.execute(inst, params)
            out = self.outcome(inst)
            history.append(dict(attempt=a + 1, params=params, outcome=out))
            if on_attempt:
                on_attempt(a, params, out)
            if out["success"] or kind in ("oracle", "naive"):
                break
        return history
