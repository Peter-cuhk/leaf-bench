"""Evaluate a visuomotor policy (VLA or WAM, e.g. pi0.5) on benchmark instances.

A VLA sends 7-D OSC actions at 20 Hz instead of the agents' robot commands. Everything else is the benchmark's own:
task scenes and instances, per-attempt budgets, attempt transitions (cross = reset, within = continue in place) and
task.outcome(). The observation has the layout of the LeRobot replay dataset (scripts/lerobot_replay.py, Recorder.state),
so a policy trained on that dataset needs no adapter. Driver: scripts/vla_eval.py.

What differs from the agents' interface, and why:
- Actions go through sk._act, not env.step: the tasks' per-step monitors and failure injections live there.
- sk.grip and sk.yaw are kept in step with the policy, because outcome() and go_home() use them (Skills.hold holds
  sk.yaw, not the current orientation) and set_gripper hooks run with steps=0 once the fingers have settled.
- The hidden offset of L1 tasks is applied in Skills.move_to / YawSkills.R0, which direct actions bypass. The policy still
  reads its proprioception in the robot's believed frame (frame="believed"), as the agents do, but an L1 result does not
  measure the same trap as for an agent: report those tasks separately.
- There is no `finish`: an attempt ends when its simulated-time budget runs out or the arm has been idle for idle_s.
"""
import os
import select
import time

import msgpack
import numpy as np

from . import envs
from .agent import camera as C
from .skills import ROT_SCALE

CONTROL_HZ = 20
GRIP_SETTLE = 15  # control steps the fingers get before the set_gripper hooks fire (Skills.set_gripper's default)
IDLE_EEF_M = 0.001  # the grasp point moved less than this over idle_s, with the gripper command unchanged


def _rotz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def read_state(env, sk, frame="believed"):
    """8-D state: eef position (world, m), eef orientation (axis-angle), two finger joints -- the dataset's layout.
    frame="believed" applies the hidden calibration errors the way everything shown to an agent does (Skills.bias,
    YawSkills.yaw_bias; robot_server._believed_pose); without such an error it equals frame="true"."""
    import robosuite.utils.transform_utils as T
    d, rob = env.sim.data, env.robots[0]
    pos = np.array(d.site_xpos[rob.eef_site_id], np.float64)
    quat = T.convert_quat(np.array(d.get_body_xquat(rob.robot_model.eef_name), np.float64), to="xyzw")
    if frame == "believed":
        pos = pos - np.asarray(sk.bias, np.float64)
        beta = float(getattr(sk, "yaw_bias", 0.0))
        if beta:
            quat = T.mat2quat(_rotz(-beta) @ T.quat2mat(quat))
    elif frame != "true":
        raise ValueError(f"unknown proprioception frame {frame!r}")
    grip = np.array([d.qpos[x] for x in rob._ref_gripper_joint_pos_indexes], np.float64)
    return np.concatenate([pos, np.asarray(T.quat2axisangle(quat), np.float64), grip]).astype(np.float32)


def task_prompt(task, inst):
    """The instruction an agent gets for this instance (robot_server.instruction): some tasks build it per instance."""
    hook = getattr(task, "agent_instruction", None)
    return hook(inst, "direct") if hook is not None else task.instruction


def read_obs(task, inst, res=256, frame="believed"):
    """The observation a policy receives, in the openpi request format. Images are uint8 HWC, upright."""
    env = task.env
    return {"observation/image": envs.render(env, C.mj_cam("agentview"), res),
            "observation/wrist_image": envs.render(env, C.mj_cam("wrist"), res),
            "observation/state": read_state(env, task.sk, frame),
            "prompt": task_prompt(task, inst)}


class PolicyActuator:
    """Applies one policy action to the task's Skills. a = (dpos, drot, gripper) in [-1, 1], scaled like Skills._act;
    gripper > 0 closes (dataset convention: -1 open, +1 close)."""

    def __init__(self, task):
        self.task = task
        self.sk = task.sk
        self.apply = getattr(self.sk, "policy_step", self.sk._act)
        self.close = self.sk.grip > 0
        self.wait = 0

    def _sync_yaw(self):
        sk = self.sk
        R = sk.eef_mat() @ sk.R0.T
        sk.yaw = float(np.arctan2(R[1, 0], R[0, 0]))

    def step(self, action):
        sk = self.sk
        a = np.clip(np.asarray(action, np.float64), -1.0, 1.0)
        close = bool(a[6] > 0)
        if (sk.grip > 0) != self.close:  # the task moved the jaws itself (l6_sequence_resume's emergency stop)
            self.close, self.wait = sk.grip > 0, 0
        if getattr(self.task, "_latch", None) is not None:
            # The task is driving the arm (env.step ignores the action) until "the current primitive has returned" and
            # the arm is home. A policy has no primitives, so only the arm reaching home ends the routine.
            sk.log.append(dict(prim="vla_step"))
        elif close != self.close:
            self.close, self.wait = close, GRIP_SETTLE
            sk.grip = 1.0 if close else -1.0
        self.apply(a[:3] * sk.pos_scale, a[3:6] * ROT_SCALE, sk.grip)
        self._sync_yaw()
        if self.wait:
            self.wait -= 1
            if not self.wait:
                sk.set_gripper(self.close, steps=0)


def _judge(task, inst):
    finish = getattr(task.sk, "finish_policy_motion", None)
    if finish:
        finish()
    return task.outcome(inst)


def probe_success(task, inst, timeout=120.0):
    """Would outcome() call this a success right now? outcome() steps the simulator and changes the task's monitors, so
    it runs in a forked copy of this process; the attempt in the parent is untouched."""
    r, w = os.pipe()
    pid = os.fork()
    if pid == 0:
        code = 1
        try:
            os.close(r)
            os.write(w, b"1" if _judge(task, inst)["success"] else b"0")
            code = 0
        finally:
            os._exit(code)
    os.close(w)
    ready = select.select([r], [], [], timeout)[0]
    got = os.read(r, 1) if ready else b""
    os.close(r)
    if not ready:
        os.kill(pid, 9)
    os.waitpid(pid, 0)
    return got == b"1"


# ---------------------------------------------------------------- policies
class PolicyEnded(Exception):
    """The policy has no more actions (a replayed recording ran out)."""


class ZeroPolicy:
    """Holds still with the gripper open. Smoke tests only."""
    metadata = dict(policy="zero")

    def reset(self):
        pass

    def infer(self, obs):
        a = np.zeros((10, 7), np.float32)
        a[:, 6] = -1.0
        return a


class ReplayPolicy:
    """Replays recorded actions open loop, ignoring the observation. Used to test the evaluator against the recorded
    verdicts (scripts/vla_acceptance.py)."""
    metadata = dict(policy="replay")

    def __init__(self, actions, chunk=5, on_obs=None):
        self.actions, self.chunk, self.on_obs = actions, int(chunk), on_obs
        self.t = 0

    def reset(self):
        pass

    def infer(self, obs):
        if self.t >= len(self.actions):
            raise PolicyEnded()
        if self.on_obs is not None:
            self.on_obs(self.t, obs)
        chunk = self.actions[self.t:self.t + self.chunk]
        self.t += len(chunk)
        return chunk


def _pack(o):
    if isinstance(o, np.ndarray):
        return {b"__ndarray__": True, b"data": o.tobytes(), b"dtype": o.dtype.str, b"shape": o.shape}
    if isinstance(o, np.generic):
        return {b"__npgeneric__": True, b"data": o.item(), b"dtype": o.dtype.str}
    return o


def _unpack(o):
    if b"__ndarray__" in o:
        return np.ndarray(buffer=o[b"data"], dtype=np.dtype(o[b"dtype"]), shape=o[b"shape"])
    if b"__npgeneric__" in o:
        return np.dtype(o[b"dtype"]).type(o[b"data"])
    return o


class WebsocketPolicy:
    """Client of a policy server speaking the openpi websocket protocol (openpi scripts/serve_policy.py; StarVLA's
    WebsocketPolicyServer, which wraps the reply in {"status", "data"})."""

    def __init__(self, url, open_timeout=300):
        from websockets.sync.client import connect
        # No keepalive pings: the server cannot answer them while it runs a request, and the first request may compile
        # the model for minutes.
        self.ws = connect(url, compression=None, max_size=None, open_timeout=open_timeout, ping_interval=None)
        self.metadata = msgpack.unpackb(self.ws.recv(), object_hook=_unpack)

    def reset(self):
        pass

    def infer(self, obs):
        self.ws.send(msgpack.packb(obs, default=_pack))
        out = self.ws.recv()
        if isinstance(out, str):  # openpi sends the server's traceback as text
            raise RuntimeError(f"policy server error: {out}")
        out = msgpack.unpackb(out, object_hook=_unpack)
        if out.get("status") == "error":
            raise RuntimeError(f"policy server error: {out.get('error')}")
        return np.asarray(out.get("data", out)["actions"])

    def close(self):
        self.ws.close()


# ---------------------------------------------------------------- attempts
def budget_steps(task):
    """Control steps per attempt: the agents' simulated-time budget (robot_server._sim_budget) at 20 Hz."""
    return int(round(3.0 * int(getattr(task, "agent_max_steps", 40)) * CONTROL_HZ))


def run_attempt(task, inst, policy, max_steps, replan=5, res=256, frame="believed", idle_s=5.0, probe_every_s=5.0,
                on_frame=None, send_step=False):
    """Drive the policy until the budget or an idle arm ends the attempt. Returns timing and the first time a forked
    outcome() check saw success (what an evaluator stopping at first success would have counted).

    send_step: also send "lff/attempt_step" (control steps since this attempt began; 0 on its first request), so a
    policy with episode memory (e.g. DM0.5-MEM) can key its history by step and clear it at every new attempt. Off by
    default: the observation is then exactly the openpi LIBERO format as before."""
    sk = task.sk
    act = PolicyActuator(task)
    step0 = sk.n_steps
    idle_steps = int(idle_s * CONTROL_HZ) if idle_s else 0
    probe_steps = int(probe_every_s * CONTROL_HZ) if probe_every_s else 0
    infer_s, render_s = [], 0.0
    first_ok = None
    end = "budget"
    ref_pos, ref_close, ref_t = sk.eef_pos(), act.close, 0
    t = 0
    done = False
    while t < max_steps and not done:
        t0 = time.time()
        obs = read_obs(task, inst, res, frame)
        if send_step:
            obs["lff/attempt_step"] = int(t)
        t1 = time.time()
        try:
            chunk = np.asarray(policy.infer(obs), np.float64)
        except PolicyEnded:
            end = "policy_ended"
            break
        t2 = time.time()
        render_s += t1 - t0
        infer_s.append(t2 - t1)
        if chunk.ndim != 2 or chunk.shape[1] < 7 or not np.isfinite(chunk[:, :7]).all():
            raise ValueError(f"bad action chunk from the policy: shape {chunk.shape}")
        if on_frame is not None:
            on_frame(t, obs)
        for a in chunk[:replan]:
            if t >= max_steps:
                break
            act.step(a[:7])
            t += 1
            if probe_steps and first_ok is None and t % probe_steps == 0 and probe_success(task, inst):
                first_ok = t
            if idle_steps:
                if np.linalg.norm(sk.eef_pos() - ref_pos) > IDLE_EEF_M or act.close != ref_close:
                    ref_pos, ref_close, ref_t = sk.eef_pos(), act.close, t
                elif t - ref_t >= idle_steps:
                    end, done = "idle", True
                    break
    return dict(end=end, n_steps=int(sk.n_steps - step0), first_success_step=first_ok,
                n_infer=len(infer_s), infer_s_mean=float(np.mean(infer_s)) if infer_s else None,
                infer_s_p95=float(np.percentile(infer_s, 95)) if infer_s else None, render_s=round(render_s, 2))


def run_session(task, inst, policy, k=3, max_steps=None, on_attempt=None, **kw):
    """Up to k attempts on one instance with the benchmark's attempt transitions; stops at the first success or a
    terminal failure. The policy gets no feedback and no history: a retry only differs by its sampling noise."""
    max_steps = budget_steps(task) if max_steps is None else int(max_steps)
    protocol = getattr(task, "protocol", "cross")
    attempts = []
    for attempt in range(1, k + 1):
        if attempt == 1 or protocol == "cross":
            task.reset_instance(inst)
        policy.reset()
        t0 = time.time()
        rec = run_attempt(task, inst, policy, max_steps, **kw)
        n0 = task.sk.n_steps
        out = _judge(task, inst)
        rec.update(attempt=attempt, success=bool(out["success"]), failure=out.get("failure"), detail=out.get("detail"),
                   terminal=bool(out.get("terminal")), judge_steps=int(task.sk.n_steps - n0),
                   wall_s=round(time.time() - t0, 2))
        rec["outcome"] = {key: v for key, v in out.items() if key not in ("feedback", "detail")}
        attempts.append(rec)
        if on_attempt is not None:
            on_attempt(rec)
        if rec["success"] or rec["terminal"]:
            break
    return attempts
