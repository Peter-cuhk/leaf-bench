#!/usr/bin/env python3
"""A model-free policy server speaking the protocol scripts/vla_eval.py expects (the openpi websocket protocol).
Use it to check a setup end to end, or as the skeleton of a server for your own VLA / WAM policy.

  python scripts/example_policy_server.py --port 18000 [--policy hold|wiggle] [--chunk 10]
  python scripts/vla_eval.py run --policy ws://127.0.0.1:18000 --tasks l7_offcenter_push:3002 --k 1 --out /tmp/vla_smoke

Protocol (one websocket connection per evaluation process, messages packed with msgpack, numpy arrays encoded as in
lffbench/vla.py _pack / _unpack):
  server -> client, once after connecting:  a metadata dict (anything; stored in the run's events.jsonl)
  client -> server, every replan:           an observation dict
      "observation/image"        uint8 (256, 256, 3)  agentview camera, upright
      "observation/wrist_image"  uint8 (256, 256, 3)  wrist camera, upright
      "observation/state"        float32 (8,)         grasp-point position (world, m), orientation (axis-angle),
                                                      two finger joint positions
      "prompt"                   str                  the task instruction the agents get for this instance
      "lff/attempt_step"         int                  only with vla_eval.py --send-step: control steps since the
                                                      attempt began (0 on its first request; history policies can
                                                      clear their memory when it is 0)
  server -> client:                         {"actions": float array (H, 7)}
      each row: (dx, dy, dz, drx, dry, drz, gripper) in [-1, 1], the 20 Hz end-effector delta action of the replay
      dataset (scaled like the controller's own steps); gripper > 0 closes. The client executes the first --replan
      rows of every chunk, then sends the next observation.
An attempt ends when the agents' simulated-time budget is used up or the arm has been idle for 5 s; the policy gets
no feedback between attempts (a reset only differs by its sampling noise).
"""
import argparse

import msgpack
import numpy as np
from websockets.sync.server import serve


def pack(o):
    if isinstance(o, np.ndarray):
        return {b"__ndarray__": True, b"data": o.tobytes(), b"dtype": o.dtype.str, b"shape": o.shape}
    if isinstance(o, np.generic):
        return {b"__npgeneric__": True, b"data": o.item(), b"dtype": o.dtype.str}
    return o


def unpack(o):
    if b"__ndarray__" in o:
        return np.ndarray(buffer=o[b"data"], dtype=np.dtype(o[b"dtype"]), shape=o[b"shape"])
    if b"__npgeneric__" in o:
        return np.dtype(o[b"dtype"]).type(o[b"data"])
    return o


class ExamplePolicy:
    """Replace infer() with your model. hold: stay still, gripper open. wiggle: small circles, to see the arm move."""

    def __init__(self, kind="hold", chunk=10):
        self.kind, self.chunk = kind, int(chunk)

    def infer(self, obs):
        assert obs["observation/image"].shape[-1] == 3 and obs["observation/state"].shape == (8,)
        a = np.zeros((self.chunk, 7), np.float32)
        a[:, 6] = -1.0  # open
        if self.kind == "wiggle":
            t = int(obs.get("lff/attempt_step", 0)) + np.arange(self.chunk)
            a[:, 0] = 0.3 * np.cos(t / 10.0)
            a[:, 1] = 0.3 * np.sin(t / 10.0)
        return {"actions": a}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18000)
    ap.add_argument("--policy", default="hold", choices=["hold", "wiggle"])
    ap.add_argument("--chunk", type=int, default=10, help="actions per reply")
    a = ap.parse_args()
    policy = ExamplePolicy(a.policy, a.chunk)

    def handler(ws):
        ws.send(msgpack.packb(dict(policy=f"example-{a.policy}", chunk=a.chunk), default=pack))
        for msg in ws:
            obs = msgpack.unpackb(msg, object_hook=unpack)
            ws.send(msgpack.packb(policy.infer(obs), default=pack))

    with serve(handler, a.host, a.port, compression=None, max_size=None, ping_interval=None) as server:
        print(f"example policy server ({a.policy}) on ws://{a.host}:{a.port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
