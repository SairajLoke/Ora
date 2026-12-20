"""Ora behind Addverb's policy protocol: Addverb's own `pixi run policy` loop drives the X5 arms, this adapter turns
its observations into Ora turns and Ora's hand-pose chunks into X5 joint targets.

    Ora TRT server (abc-sim preset, 3 x 450x600)  <--  this adapter (ws://127.0.0.1:8766)  <--  AddverbJEN6 `pixi run policy`

    cd Ora/envs/addverb && pixi run python ../../scripts/addverb/ora_server.py --ora ws://127.0.0.1:18371
    cd /home/interns/AddverbJEN6 && LD_LIBRARY_PATH=/home/interns/Documents/addverb-libs pixi run policy \
        --url ws://localhost:8766 --dry-run --speed-scale 0.25 --execution latest --infer-every 10 \
        --blend-steps 0 --starve-timeout 3 --prompt "<task>"

Per observation: 14 joints -> Ora's 20-D state (X5 FK, bases at ORA_ORIGINS), 3 BGR 480x640 frames -> RGB at Ora's
camera shape; one Ora turn (reasoning printed); X5 IK on the 5 rows; time-stretched by --playback-speed; safety checks;
then returned as one 14-D chunk whose first rows ("pad") repeat what the previous chunk already planned for the steps
before it ends (or before this reply can arrive), so Ora's rows start where the previous chunk ends: Addverb's loop
dates a chunk from its observation's step and would otherwise skip Ora's short (5-step) chunks as already past.

The first request after a reset returns Ora's home pose (grippers open at the safe limit) without asking Ora:
Addverb's engage step brings the arms there slowly. Any safety check that fails returns an error, so Addverb's loop
holds the arms ("server failed"); press h to home and disable.

Imports from AddverbJEN6 (read-only): inference.msgpack_numpy, inference.protocol, config.FPS.
"""
from __future__ import annotations

import argparse
import asyncio
import math
import re
import time
import traceback
from pathlib import Path

import numpy as np

ORA_ROOT = Path(__file__).resolve().parents[2]
X5_XML = ORA_ROOT / "ora/robot/addverb/x5_arm.xml"

FPS = 30                                      # Ora's control_dt = 1/30 s; Addverb's collection fps must match
ROWS = 5                                      # Ora's action_horizon (rows per turn)
ORA_ORIGINS = ((0.2525, 0.35, 0.75), (0.2525, -0.35, 0.75))   # bases in Ora's frame: 0.70 m apart, on the table
TABLE_Z = 0.75
TRUE_BASE_Z = 0.76                            # measured ~1 cm above the table: used for the safety checks only
CAMERAS = ("camera_top", "camera_left", "camera_right")      # Ora's order: top, left wrist, right wrist
CAPTURE_SHAPE = (480, 640)

# grippers: Addverb motor q -1.0824 (8.2 cm open) .. 0 (closed); Ora 0 = open (9.6 cm) .. 1 = closed
MOTOR_OPEN, GAP_OPEN_CM, ORA_GAP_CM, SAFE_OPEN = -1.0824, 8.2, 9.6, -1.0

# safety limits (world frame with the true base height)
SNAP_RAD = 0.03                               # measured joints this far past a limit are snapped onto it
MAX_STEP_RAD = 0.35                           # largest arm-joint change between consecutive 30 Hz targets: catches IK
                                              # flips; smaller replanning jumps are smoothed by Addverb's guard (its
                                              # jump_reject for readings is also 0.35). Was 0.1: refused Ora's own replans
RAMP_RAD_S = 0.5                              # from rest: joint speed of the ramp onto Ora's first row (Addverb homing's)
AT_START_RAD = 0.05                           # driven arm joints within this of Ora's home: engage is done
REPLY_ROWS = 300                             # every reply this long (10 s), filled with its last target: Addverb's
                                              # run log stacks the chunks, and a failed save skips its home-and-disable


def fixed_length(rows):
    """Fill a reply up to REPLY_ROWS by repeating its last target (= hold), as Addverb's own policies' fixed chunks
    (a longer one, after a very slow turn, is cut to REPLY_ROWS)."""
    rows = rows[:REPLY_ROWS]
    return np.vstack([rows, np.repeat(rows[-1:], REPLY_ROWS - len(rows), 0)]).astype(np.float32)
GRASP_FLOOR = TABLE_Z + 0.005                 # 0.5 cm: flat objects (a knife handle) need the pads ~0.5-1 cm up
CLAMP_MARGIN = 0.004                          # rows Ora asks below the floor are held this far above it (IK tol 2 mm)
WRIST_FLOOR = TABLE_Z + 0.04
BOX = ((0.15, 1.00), (-0.60, 0.60), (GRASP_FLOOR, 1.40))     # grasp point x, y, z
MIN_GRASP_SEP, MIN_WRIST_SEP = 0.10, 0.12


def motor_from_ora(g):
    """Ora gripper (0 open .. 1 closed) -> Addverb motor q, never opened past SAFE_OPEN."""
    gap = ORA_GAP_CM * (1.0 - np.clip(g, 0.0, 1.0))
    return np.clip(MOTOR_OPEN * gap / GAP_OPEN_CM, SAFE_OPEN, 0.0)


def ora_from_motor(q):
    return np.clip(1.0 - (GAP_OPEN_CM * q / MOTOR_OPEN) / ORA_GAP_CM, 0.0, 1.0)


class SafetyError(RuntimeError):
    pass


class X5:
    """FK (Ora state, safety points) and Ora's IK (VirtualLeaderEefController + FastIK) on the X5 model."""

    def __init__(self):
        import mujoco

        from ora.robot.controllers import VirtualLeaderEefController
        from ora.robot.yamctl import FastIK

        self.mj = mujoco
        self.model = mujoco.MjModel.from_xml_path(str(X5_XML))
        self.data = mujoco.MjData(self.model)
        self.site = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "grasp_site")
        self.wrist = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, b) for b in ("link5", "link6")]
        self.lo, self.hi = self.model.jnt_range[:, 0].copy(), self.model.jnt_range[:, 1].copy()
        self.controller = VirtualLeaderEefController(
            model=str(X5_XML), arm_joint_names=[f"joint{i}" for i in range(1, 7)] * 2,
            eef_site_names=["grasp_site"] * 2, ik_frame_origins=ORA_ORIGINS,
            continuity_cost=0.3, acceleration_cost=0.0)   # omni_yam's: 0.3 / (30 * control_dt) at 1/30 s
        self.fast = FastIK(self.controller)

    def _fk(self, q6):
        self.data.qpos[:] = q6
        self.mj.mj_kinematics(self.model, self.data)
        return (self.data.site_xpos[self.site].copy(), self.data.site_xmat[self.site].reshape(3, 3).copy(),
                [self.data.xpos[b].copy() for b in self.wrist])

    def snap(self, q14):
        """Measured joints clipped onto the X5 limits (the IK needs them in range; encoder offset at the stops)."""
        q = np.asarray(q14, np.float64).copy()
        for a in range(2):
            q[7 * a:7 * a + 6] = np.clip(q[7 * a:7 * a + 6], self.lo, self.hi)
        return q

    def state20(self, q14):
        """Ora's proprio: per arm grasp_site xyz (Ora frame), rot6d = xmat[:, :2].T, gripper 0 open .. 1 closed."""
        out = np.zeros(20)
        for a in range(2):
            p, r, _ = self._fk(q14[7 * a:7 * a + 6])
            out[10 * a:10 * a + 3] = p + ORA_ORIGINS[a]
            out[10 * a + 3:10 * a + 9] = r[:, :2].T.reshape(-1)
            out[10 * a + 9] = ora_from_motor(q14[7 * a + 6])
        return out.astype(np.float32)

    def plan(self, chunk, anchor, seed, previous):
        """Ora's 5 x 20 rows -> 5 x 14 joint rows (grippers still Ora's 0..1), as omni_yam YamKinematics.plan."""
        out = self.fast.plan(chunk, anchor, seed, previous, position_threshold=0.002,
                             rotation_threshold=float(np.deg2rad(1.0)))
        if out is not None:
            return np.asarray(out[0])
        rows = []
        for action in chunk:                     # mink fallback (also raises the original error on bad input)
            rows.append(np.asarray(self.controller.compute_joint_targets(seed, action, anchor, previous_seed_state=previous)))
            previous, seed = seed, rows[-1].copy()
        return np.asarray(rows)

    def check(self, rows, start):
        """Every target row (Addverb units) against the limits, table floor, workspace box, arm separation, step cap."""
        prev = start
        for i, q in enumerate(rows):
            if not np.isfinite(q).all():
                raise SafetyError(f"row {i}: not finite")
            pts = []
            for a in range(2):
                j = q[7 * a:7 * a + 6]
                if ((j < self.lo - 1e-6) | (j > self.hi + 1e-6)).any():
                    raise SafetyError(f"row {i} arm {a}: joints {np.round(j, 3)} outside the X5 limits")
                step = np.abs(j - prev[7 * a:7 * a + 6]).max()
                if step > MAX_STEP_RAD:
                    raise SafetyError(f"row {i} arm {a}: a joint moves {step:.3f} rad in one step (cap {MAX_STEP_RAD})")
                p, _, wrists = self._fk(j)
                base = np.array([ORA_ORIGINS[a][0], ORA_ORIGINS[a][1], TRUE_BASE_Z])
                p, wrists = p + base, [w + base for w in wrists]
                for axis, (lo, hi) in enumerate(BOX):
                    if not lo <= p[axis] <= hi:
                        raise SafetyError(f"row {i} arm {a}: grasp point {np.round(p, 3)} outside the workspace box "
                                          f"({'xyz'[axis]} {lo}..{hi}; z floor = table + {GRASP_FLOOR - TABLE_Z:.3f} m)")
                low = min(w[2] for w in wrists)
                if low < WRIST_FLOOR:
                    raise SafetyError(f"row {i} arm {a}: wrist {low - TABLE_Z:+.3f} m from the table "
                                      f"(floor +{WRIST_FLOOR - TABLE_Z:.3f})")
                pts.append((p, wrists[1]))
            if np.linalg.norm(pts[0][0] - pts[1][0]) < MIN_GRASP_SEP:
                raise SafetyError(f"row {i}: grasp points {np.linalg.norm(pts[0][0] - pts[1][0]):.3f} m apart "
                                  f"(min {MIN_GRASP_SEP})")
            if np.linalg.norm(pts[0][1] - pts[1][1]) < MIN_WRIST_SEP:
                raise SafetyError(f"row {i}: wrists {np.linalg.norm(pts[0][1] - pts[1][1]):.3f} m apart "
                                  f"(min {MIN_WRIST_SEP})")
            prev = q


def rot6d_angle_deg(r6):
    """Rotation angle of a rot6d (two columns) in degrees: the size of Ora's per-row rotation delta."""
    c0 = r6[:3] / np.linalg.norm(r6[:3])
    c1 = r6[3:] - c0 @ r6[3:] * c0
    c1 /= np.linalg.norm(c1)
    trace = c0[0] + c1[1] + np.cross(c0, c1)[2]
    return float(np.degrees(np.arccos(np.clip((trace - 1) / 2, -1, 1))))


def describe_chunk(chunk):
    """Per arm: first and last row's requested move from the anchor (cm, deg) and gripper."""
    out = []
    for a, side in enumerate("LR"):
        b = 10 * a
        moves = [f"{np.linalg.norm(chunk[r, b:b + 3]) * 100:.1f}cm/{rot6d_angle_deg(chunk[r, b + 3:b + 9]):.1f}deg"
                 for r in (0, -1)]
        out.append(f"{side} row0 {moves[0]} row4 {moves[1]} grip {chunk[-1, b + 9]:.2f}")
    return "; ".join(out)


def stretch(start, rows, speed):
    """Play `rows` (one per 1/30 s at speed 1) at `speed`: round(len / speed) targets, linear in joint space from `start`."""
    knots = np.vstack([start, rows])
    n = int(round(len(rows) / speed))
    u = np.arange(1, n + 1) * len(rows) / n       # position in row units, ending exactly on the last row
    i = np.minimum(np.floor(u).astype(int), len(rows) - 1)
    f = (u - i)[:, None]
    return knots[i] * (1 - f) + knots[np.minimum(i + 1, len(rows))] * f


class Adapter:
    def __init__(self, args):
        from ora.robot.poses import HOME_Q

        self.args, self.x5 = args, X5()
        self.shape = tuple(int(v) for v in args.camera_shape.split("x"))
        self.home = np.asarray(HOME_Q, np.float64).copy()
        self.home[[6, 13]] = SAFE_OPEN               # Ora home with the grippers open (Addverb units)
        self.client = None
        self.reset_state()

    def save_log(self):
        """This episode's turns -> outputs/addverb/ora_turns_<time>.npz (gitignored): measured, state, chunk, targets."""
        if not getattr(self, "turns", None):
            return
        out = ORA_ROOT / "outputs/addverb"
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"ora_turns_{time.strftime('%Y%m%d_%H%M%S')}.npz"
        keys = ("t", "measured", "state", "chunk", "joint_rows", "targets", "pad", "ora_ms", "refused", "clamped")
        np.savez_compressed(path, **{k: np.array([t.get(k) for t in self.turns], dtype=object) for k in keys},
                            reasoning=np.array(["\n".join(t.get("reasoning", [])) for t in self.turns]))
        print(f"turn log: {path}", flush=True)
        self.turns = []

    def reset_state(self):
        self.save_log()
        self.turns = []
        self.homed, self.engage_t = False, None
        self.text_path = None                         # this episode's reasoning log (opened when Ora's episode starts)
        self.plan_t0 = self.plan_rows = None          # last reply: wall time of its row 0, its 14-D rows (Addverb units)
        self.ora_rows = None                          # its last two IK rows (Ora grippers): the next IK seed

    def metadata(self):
        from AddverbJEN6.config import FPS as ADDVERB_FPS

        if int(ADDVERB_FPS) != FPS:
            raise SystemExit(f"collection.yaml fps is {ADDVERB_FPS}; Ora runs at {FPS} Hz")
        n = int(round(ROWS / self.args.playback_speed))
        lo = np.concatenate([np.r_[self.x5.lo, SAFE_OPEN]] * 2)
        hi = np.concatenate([np.r_[self.x5.hi, 0.0]] * 2)
        img = {"type": "VISUAL", "shape": [3, *CAPTURE_SHAPE]}
        return {"policy_type": "ora", "checkpoint": f"Ora via {self.args.ora}", "framework": "Ora streaming (TRT)",
                "input_features": {"observation.state": {"type": "STATE", "shape": [14]},
                                   **{f"observation.images.{c}": img for c in CAMERAS}},
                "action_dim": 14, "fps": FPS, "chunk_size": REPLY_ROWS, "execution": "latest", "replan_steps": n,
                "n_obs_steps": 1, "supports_reset": True, "action_min": lo, "action_max": hi}

    async def reset(self):
        if self.client is not None:
            try:
                await self.client.__aexit__(None, None, None)
            finally:
                self.client = None
        self.reset_state()

    def _planned(self, t):
        """What the last reply planned for wall time t (its last row after it ends)."""
        j = int(round((t - self.plan_t0) * FPS))
        return self.plan_rows[min(max(j, 0), len(self.plan_rows) - 1)]

    async def infer(self, obs):
        from AddverbJEN6.inference import protocol
        from ora.robot.cameras import resize_camera_rgb
        from ora.robot.client import StreamingPolicyClient

        t_obs = time.monotonic()                     # ~ the step Addverb's loop dates this chunk from
        measured = self.x5.snap(np.asarray(obs[protocol.STATE], np.float64))
        if not self.homed:                           # until the driven arms reach Ora's home: keep sending it, do not ask Ora
            driven = [0, 1] if self.args.arm == "both" else [0 if self.args.arm == "left" else 1]
            away = max(np.abs(measured[7 * a:7 * a + 6] - self.home[7 * a:7 * a + 6]).max() for a in driven)
            rows = np.repeat(self.home[None], int(round(ROWS / self.args.playback_speed)), 0)
            self.plan_t0, self.plan_rows, self.ora_rows = t_obs, rows, None
            if away > AT_START_RAD:                  # Addverb's engage is still bringing the arm there (slowly)
                if self.engage_t is None:
                    self.engage_t = t_obs
                    print(f"start pose {np.round(self.home, 2).tolist()}: waiting for the {self.args.arm} arm(s) "
                          f"to get there before asking Ora", flush=True)
                return {"actions": fixed_length(rows), "server_timing": {"infer_ms": 0.0}}
            self.homed = True
            print(f"at the start pose after {t_obs - (self.engage_t or t_obs):.1f} s; asking Ora", flush=True)

        images = [resize_camera_rgb(protocol.decode_image(obs[f"observation.images.{c}"]), self.shape) for c in CAMERAS]
        state = self.x5.state20(measured)
        if self.client is None:
            client = await StreamingPolicyClient(self.args.ora, robot_id="addverb-x5").__aenter__()
            try:
                served = [tuple(s[:2]) for s in client.hello.get("camera_shapes") or []]
                if served != [self.shape] * 3:   # a TRT engine fixes its camera shapes at launch (--preset)
                    raise RuntimeError(f"Ora serves cameras {served}, this adapter sends {[self.shape] * 3}: "
                                       f"pass --camera-shape to match the server's --preset")
                prompt = str(obs.get(protocol.PROMPT) or self.args.prompt or "")
                await client.start(prompt)
            except BaseException:
                client.session_id = None         # never started: close the socket without a close_episode
                await client.__aexit__(None, None, None)
                raise
            self.client = client
            print(f"Ora episode started: {prompt!r}", flush=True)
            # reasoning log: outputs/reasonings/<prompt>_<mmDD_HHMM>.txt, one entry per turn, flushed as it arrives
            name = re.sub(r"_+", "_", re.sub(r"[^A-Za-z0-9_-]", "", re.sub(r"\s+", "_", prompt.strip())))[:120] or "no_prompt"
            out = ORA_ROOT / "outputs/reasonings"
            out.mkdir(parents=True, exist_ok=True)
            self.text_path = out / f"{name}_{time.strftime('%m%d_%H%M')}.txt"
            self.text_t0 = time.monotonic()
            with open(self.text_path, "a") as f:
                f.write(f"prompt: {prompt}\n\n")
            print(f"reasoning log: {self.text_path}", flush=True)
        t0 = time.monotonic()
        turn = await self.client.act(images, state)
        ora_ms = (time.monotonic() - t0) * 1e3
        for text in turn.reasoning:
            print(f"[Ora thinks] {text.strip()}", flush=True)
        if turn.reasoning and self.text_path is not None:
            with open(self.text_path, "a") as f:
                for text in turn.reasoning:
                    f.write(f"[turn {len(self.turns) + 1}  t={t0 - self.text_t0:.1f}s  {ora_ms:.0f} ms  "
                            f"wall {time.time():.2f}] {text.strip()}\n\n")   # wall: to sync with run_policy_rec.py videos
        if turn.actions is None:
            raise RuntimeError("Ora closed the episode")
        chunk = np.asarray(turn.actions, np.float64).reshape(ROWS, 20)
        rec = {"t": t_obs, "measured": measured, "state": state, "chunk": chunk, "ora_ms": ora_ms,
               "reasoning": list(turn.reasoning), "refused": None}
        self.turns.append(rec)
        print(f"turn {len(self.turns)}: {ora_ms:.0f} ms; Ora asks {describe_chunk(chunk)}", flush=True)
        try:
            return self._plan_reply(chunk, measured, state, t_obs, ora_ms, rec)
        except Exception as e:
            rec["refused"] = str(e)
            self.save_log()
            raise

    def _plan_reply(self, chunk, measured, state, t_obs, ora_ms, rec):

        # where the new rows start: after the previous chunk, and never before this reply can arrive
        t_ready = time.monotonic() + 1.0 / FPS
        prev_end = None if self.plan_rows is None else self.plan_t0 + (len(self.plan_rows) - 1) / FPS
        playing = prev_end is not None and prev_end >= t_ready and self.ora_rows is not None
        n_pad = math.ceil(((prev_end if playing else t_ready) - t_obs) * FPS) + 1
        if playing:                                  # continue from the previous plan (Ora's seed = its tail)
            seed, previous = self.ora_rows[-1], self.ora_rows[-2]
            start = self.plan_rows[-1]
        else:                                        # from rest: the measured pose
            seed = measured.copy()
            seed[[6, 13]] = ora_from_motor(measured[[6, 13]])
            previous, start = None, measured
        # table floor: Ora (trained where the table stops the hand) asks a little below the object; hold such rows at the
        # floor (+ margin for IK tolerance) instead of refusing. Everything else in the row stays as Ora asked.
        # Ora's frame puts the bases at z 0.75 (ORA_ORIGINS), the checks at the true 0.76: convert the floor to Ora's frame.
        chunk = chunk.copy()
        clamped = 0
        for a in range(2):
            lowest = GRASP_FLOOR + CLAMP_MARGIN - (TRUE_BASE_Z - ORA_ORIGINS[a][2])
            dz_min = lowest - state[10 * a + 2]
            low = chunk[:, 10 * a + 2] < dz_min
            chunk[low, 10 * a + 2] = dz_min
            clamped += int(low.sum())
        rec["clamped"] = clamped
        if clamped:
            print(f"  floor: {clamped} row(s) held at table + {(GRASP_FLOOR + CLAMP_MARGIN - TABLE_Z) * 100:.1f} cm", flush=True)
        joint_rows = self.x5.plan(chunk, state.astype(np.float64), seed, previous)
        rows = joint_rows.copy()
        rows[:, [6, 13]] = motor_from_ora(joint_rows[:, [6, 13]])
        targets = stretch(start, rows, self.args.playback_speed)
        if not playing:   # from rest: Ora's row 0 is already ahead of the observed pose; ramp there first (Ora's recovery blend)
            dist = np.abs(rows[0] - start)[[0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]].max()
            n_ramp = max(1, math.ceil(dist / (RAMP_RAD_S / FPS)))
            ramp = start + np.outer(np.arange(1, n_ramp + 1) / n_ramp, rows[0] - start)
            targets = np.vstack([ramp, stretch(rows[0], rows[1:], self.args.playback_speed)])
        rec.update(joint_rows=joint_rows, targets=targets, pad=n_pad)
        # no safety checks here (removed 2026-12-20 on request; X5.check is kept but unused): Addverb's guard limits
        # speed / acceleration / jerk only, so the e-stop and `h` are the only stops for table or arm contact
        pad = np.stack([self._planned(t_obs + k / FPS) if playing else measured for k in range(n_pad)])
        out = np.vstack([pad, targets])
        self.plan_t0, self.plan_rows = t_obs, out
        self.ora_rows = joint_rows[-2:].copy()
        if self.args.verbose:
            print(f"turn {ora_ms:.0f} ms, pad {n_pad}, {'continues' if playing else 'from rest'}, "
                  f"grippers {np.round(rows[-1, [6, 13]], 2)}", flush=True)
        return {"actions": fixed_length(out), "server_timing": {"infer_ms": ora_ms}}


async def serve(args):
    import websockets.asyncio.server as ws_server
    import websockets.frames

    from AddverbJEN6.inference import msgpack_numpy, protocol

    adapter = Adapter(args)
    meta = adapter.metadata()
    busy = []

    async def handler(ws):
        if busy:
            await ws.send("Ora adapter busy: already serving a client")
            await ws.close(code=websockets.frames.CloseCode.TRY_AGAIN_LATER, reason="busy")
            return
        busy.append(ws.remote_address)
        packer = msgpack_numpy.Packer()
        print(f"client {ws.remote_address} connected", flush=True)
        try:
            await ws.send(packer.pack(meta))
            async for message in ws:
                try:
                    obs = msgpack_numpy.unpackb(message)
                    if obs.get(protocol.RESET):
                        await adapter.reset()
                        reply = {protocol.RESET: True}
                        print("reset", flush=True)
                    else:
                        reply = await adapter.infer(obs)
                    await ws.send(packer.pack(reply))
                except Exception as e:  # noqa: BLE001 - Addverb's loop holds the arms on a text reply
                    why = f"SAFETY: {e}" if isinstance(e, SafetyError) else traceback.format_exc()
                    print(f"refused, arms will hold: {why}", flush=True)
                    await ws.send(why)
                    await ws.close(code=websockets.frames.CloseCode.INTERNAL_ERROR, reason="see previous frame")
                    return
        finally:
            await adapter.reset()
            busy.clear()
            print("client disconnected", flush=True)

    async with ws_server.serve(handler, args.host, args.port, compression=None, max_size=None):
        print(f"Ora adapter on ws://{args.host}:{args.port} -> Ora at {args.ora}; playback x{args.playback_speed}, "
              f"cameras {args.camera_shape}, bases {ORA_ORIGINS}", flush=True)
        await asyncio.Future()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ora", default="ws://127.0.0.1:18371", help="Ora's streaming server (TRT)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8766)
    p.add_argument("--playback-speed", type=float, default=0.5, help="0.25..1.0, as Ora's own real station")
    p.add_argument("--camera-shape", default="450x600", help="HxW the Ora server was launched with (abc-sim: 450x600)")
    p.add_argument("--prompt", default=None, help="used if Addverb's loop sends none")
    p.add_argument("--verbose", action="store_true", help="one line per turn")
    p.add_argument("--arm", choices=["left", "right", "both"], default="both",
                   help="the arms Addverb's loop drives (its --arm): Ora is asked once these reach the start pose")
    args = p.parse_args()
    if not 0.25 <= args.playback_speed <= 1.0:
        p.error("--playback-speed must be between 0.25 and 1.0")
    asyncio.run(serve(args))


if __name__ == "__main__":
    main()
