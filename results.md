


## Overall Pipeline

Robot → adapter → Ora (request, top row), then back (reply, bottom row).

```
      ROBOT  (A/ = AddverbJEN6/src/AddverbJEN6/)            ADAPTER  O/scripts/addverb/ora_server.py           ORA  (O/ = ora-omni/Ora/)
┌ SENSE ─────────────────────────┐            ┌ ADAPTER IN  infer() ───────────┐            ┌ ORA SERVER ────────────────┐
│ Cameras ×3  BGR 480×640        │            │ 1 snap joints to limits        │            │ O/scripts/export/          │
│   A/camera_thread.py           │ joints[14] │ 2 start gate: at HOME_Q?       │ state[20]  │   serve_trt.sh             │
│ X5 arms: 7 joints/arm          │ + 3 images │   (O/ora/robot/poses.py)       │ + 3 images │ → serve_qwen35_trt_        │
│   addverb_arms_interface.so    │──────────► │ 3 FK → Ora state f32[20]       │ ──────────►│   streaming.py             │
│ Station → policy client        │  ws :8766  │   (O/ora/robot/addverb/        │  ws :18371 │                            |
|weights:                        │            |                                |            |                            |
│   A/inference/client.py        │            │    x5_arm.xml)                 │            |  O/.cache/models/policy    │
│   A/inference/client.py        │            │ 4 resize → RGB 450×600         │            │   (BF16, TensorRT-LLM)     │
└────────────────────────────────┘            └────────────────────────────────┘            │                            │
                                              ↺ not homed: reply HOME_Q, no Ora             │ in : 3 imgs + state[20]    │
┌ ACT ───────────────────────────┐            ┌ ADAPTER OUT  _plan_reply() ────┐            │      + prompt              │
│ engage / run                   │            │ 5 IK  O/ora/robot/yamctl.py,   │            │ out: reasoning text        │
│   A/inference/run_policy.py    │ actions    │       controllers.py           │   5×20     │      + actions 5×20        │
│ → PolicyLeader                 │◄────────── │ 6 gripper map, time stretch    │  ◄──────── │                            │
│   A/inference/policy_leader.py │ [300×14]   │ 7 (checks removed 12-20)       │  ws :18371 │                            │
│ → safety guard                 │  ws :8766  │   table floor, hand distance   │            │                            │
│   A/teleop_guard.py            │            │ 8 pad → actions f32[300×14]    │            │                            │
│   config/robot.yaml            │            │ floor clamp at table + 0.9 cm  │            │                            │
│ → X5 arms over CAN             │            └────────────────────────────────┘            └────────────────────────────┘
└────────────────────────────────┘
      ▲ arms move → next observation (loop repeats at 30 Hz)
```

### The reply: `actions f32[300 × 14]`

Built by `O/scripts/addverb/ora_server.py` `_plan_reply()` · played by `A/inference/ensembler.py` `action(t)`

```
 columns (Addverb units, rad):   0–5 left joint1–6 │ 6 left gripper motor │ 7–12 right joint1–6 │ 13 right gripper motor

 row:  0                    n_pad                          n_pad + len(targets)                        299
       ├──────── PAD ────────┼──────── ORA TARGETS ──────────┼──────────────── HOLD ────────────────────┤
       │ what the previous   │ [ramp*] then                  │ last target repeated                     │
       │ reply already plans │ + Ora's 5 rows after IK,      │ (= stand still)                          │
       │ for these steps     │   stretched to 5/speed rows   │                                          │
       │ (from rest: the     │   (speed 0.3 → ~17 rows)      │                                          │
       │  measured pose)     │                               │                                          │
       ▲ row 0 = step of the observation (obs_step)
                             ▲ ≈ when this reply arrives, or when the previous plan ends (whichever is later)

 PAD          _plan_reply L328-332, L351 (_planned L264)   n_pad = ceil((start − t_obs) × 30) + 1
 ORA TARGETS  X5.plan (IK) L340 → motor_from_ora L342 → stretch() L199 → ramp L344-348 → X5.check L350
 HOLD         fixed_length() L57                           fills up to REPLY_ROWS = 300
 before homed all 300 rows = HOME_Q (Adapter.infer L276-286)
 * ramp: only when no earlier Ora plan is still playing (Ora's first turn after homing, or after a late reply).
   Engage is over by then, and Ora's row 0 is 2–5 cm ahead of the arm: going there at once breaks the 0.1 rad/step
   check, so the arm is moved to row 0 at ≤ 0.5 rad/s (RAMP_RAD_S) first.
```

How Addverb plays it: `run_policy.py` stores the reply with the step of its observation (`ens.add(chunk, obs_step)`, L382);
`ensembler.py` plays `chunk[t − obs_step]` at step `t` (L73/L82) and drops replies that end before `t` (L67).
So PAD rows are already in the past when the reply arrives and are skipped; they keep Ora's rows from being skipped too.
With `--execution latest` the next reply takes over after `--infer-every` steps, so HOLD is only played if the next reply is late.

### Engage (Addverb's slow start)
- Each run (and each resume with `r`) starts in `phase="engage"`: the arm is sent to row 0 of the first reply, at `recovery_scale` 0.25 × `--speed-scale` of the guard's speed limits.
- When every driven arm is within `recovery_done_tol` 0.05 rad and nearly still, the guard sets its speed back to full (`scale = 1.0`); the loop then calls `start_run()` and plays replies normally. Not done within `ENGAGE_TIMEOUT_S` → abort.
- Our adapter's first replies are `HOME_Q`, so engage brings the arm to home; Ora is asked only once the arm is there.
- Why not ask Ora during engage: Ora's actions are deltas from the pose it observed, but the arm is still moving (engage took 6.6 s at `--speed-scale 0.22`), so its first targets jumped and failed the 0.1 rad/step check (0.104, 0.173 rad).
- Files: `A/inference/run_policy.py` (phase switch, L375-380 and L416-422) · `A/teleop_guard.py` (slow tracking, L438-443) · `AddverbJEN6/config/robot.yaml` (`recovery_scale`, `recovery_done_tol`).

### Start pose `HOME_Q` (from the original Ora code, not chosen by us)
- Defined by the Ora authors in `O/ora/robot/poses.py:8` (upstream commit `a5a61e6`): 14 joint angles (rad) for Ora's **YAM** arms, 6 joints + gripper per arm, left then right:
  left `[-0.207, 0.473, 0.994, -0.704, -0.308, -0.329, 0]`, right `[0.202, 0.390, 1.118, -0.873, 0.133, 0.426, 0]`.
- Ora starts every episode here: sim reset in `O/ora/playground/stations/abc_da.py:310`, real YAM station ramps to it in `O/ora/playground/stations/yam_real.py:147`.
- Our adapter reuses it unchanged on the X5 (`ora_server.py` L211-217): grippers set to safe-open −1.0, checked against the X5 limits at start. On the X5 the grasp point is 35–37 cm above the table (TCP 0.19).
- Caveat: the same joint angles give a different hand pose on the X5 than on the YAM (different link lengths); not compared yet. `addverb-integration.md` W8 still lists `[0, 1.047, 1.047, 0, 0, 0]` (the sim scenes' keyframe, e.g. `O/ora/sim/abc/tasks/reasoning_pnp/group_b/scene_template.py:24`); the code uses `poses.HOME_Q`.

### FK / IK (adapter)
- **Model:** `O/ora/robot/addverb/x5_arm.xml`: X5 joints, limits and `grasp_site` (tool point, 0.15 m past joint 6), from `X5.urdf`.
- **FK** (joints → hand pose): `X5._fk` in `O/scripts/addverb/ora_server.py` runs MuJoCo `mj_kinematics` and reads `grasp_site`'s position and rotation; `X5.state20` adds the base origin and builds Ora's 20 numbers (xyz, rot6d, gripper per arm).
- **IK** (hand pose → joints): `X5.plan` → `FastIK.plan` in `O/ora/robot/yamctl.py` (C code in `O/ora/robot/yamctl.c`).
  Target per row: rotation = Ora's Δrotation × observed rotation; position = observed xyz + Ora's Δxyz.
  Solved as a small optimisation (mink `FrameTask`, position weight 2, orientation weight 1, plus a continuity cost 0.3 to keep steps smooth, within joint limits); accepted within 2 mm and 1°.
- **Fallback:** if FastIK fails, `VirtualLeaderEefController.compute_joint_targets` in `O/ora/robot/controllers.py` (the same algorithm in Python/mink) solves it, or raises the error.

| Module | File | Uses |
|---|---|---|
| Adapter | `O/scripts/addverb/ora_server.py` | `x5_arm.xml` (from `X5.urdf`), `HOME_Q` |
| Ora | `O/scripts/serve_qwen35_trt_streaming.py` | BF16 weights, preset `O/ora/playground/presets.py` |
| Guard | `A/teleop_guard.py` | `config/robot.yaml` |
| Arm driver | `addverb_arms_interface.so` | CAN, `addverb-libs/*.so` |

**Data at each arrow**
- **Robot → adapter:** 14 joint angles (rad; per arm 6 joints + gripper motor) + 3 BGR 480×640 images + prompt. Joints, not hand poses: the adapter runs FK (`x5_arm.xml`) to get Ora's state.
- **Ora state `[20]` / actions `5×20`:** 20 = 2 arms × (hand xyz 3 + rot6d 6 + gripper 1, 0 open..1 closed); 5 = Ora's plan length per turn (`ROWS`, 5 steps at 30 Hz). Hand poses, so the adapter runs IK back to joints.
- **Adapter → robot `300×14`:** joint targets, padded to `REPLY_ROWS` = 300 (10 s) by repeating the last row (= hold). Addverb's `save_log` stacks all replies with `np.stack`, so they must be the same length; variable lengths crashed it before homing → drive fault 13.

**Safety checks: removed on 2026-12-20** (they refused Ora's normal near-table moves). Neither Addverb's guard (speed/acc/jerk, bad readings, bus) nor Ora's YAM monitor stops on contact, so the e-stop and `h` are the only stops for table or arm contact. Kept: the floor clamp (rows held at table + 0.9 cm), joint readings clipped to the X5 limits. The list below is what `X5.check` did (kept in the code, unused):
- measured joints: snapped onto the limit if ≤ 0.03 rad past it, else refused
- targets inside the X5 joint limits; ≤ 0.35 rad per joint per 30 Hz step (was 0.1 until 2026-12-20; Addverb’s guard smooths smaller jumps); finite values
- grasp point in box x 0.15–1.00, y ±0.60, z ≤ 1.40 m
- grasp point ≥ 0.5 cm (was 1.5 cm until 2026-12-20: too high for flat objects), wrists ≥ 4 cm above the table
  - Rows where Ora asks below the floor are **clamped**, not refused: held at table + 0.9 cm (`CLAMP_MARGIN` 4 mm for IK tolerance), rest of the row unchanged (`_plan_reply`). Ora learned in sim, where the table stops the hand, so it always asks a bit below the object.
  - The table is not sensed: it is fixed in `ora_server.py` (`TABLE_Z = 0.75`, bases at `TRUE_BASE_Z = 0.76`, measured), and the grasp point's height comes from FK (link lengths + 0.19 m tool) relative to the base. So the floor is only right if base height, link lengths and tool length are right.
- grasp points ≥ 10 cm and wrists ≥ 12 cm apart



Ora Params 

inference time (BF16, one RTX 4090, from `ora_ms` in `outputs/addverb/ora_turns_*.npz` = time around `client.act()` in `ora_server.py`; 23 real-arm runs, Dec 18 + 20):
- action-only turn: **≈ 220–230 ms** (p90 ≈ 232 ms) → 5 rows = 167 ms of motion at speed 1.0, so Ora is ~1.35× slower than real time
- turn with reasoning text: **≈ 1.1–2.0 s**
- first turn of an episode (prompt + first images): **≈ 3.8–6.7 s**
- Addverb's round trip `rtt` (`runs/policy_*.npz`, timed in `A/inference/client.py` L142-144): JPEG-encode 3 images → send → adapter (resize, FK, **Ora turn**, IK) → reply unpacked. Median ≈ 230 ms vs `ora_ms` ≈ 220 ms: everything except Ora adds only ~5–10 ms, so **Ora is the bottleneck**.

context size: **65,536 tokens**: Ora's working memory per episode (prompt + each observation ≈ 980 tokens + reasoning text; action-turn observations are dropped, reasoning turns stay ≈ 1k each), so it fills ≈ 1k per reasoning turn and the episode fails when full.
Original code: server default `DEFAULT_CONTEXT_TOKENS = 16384` (`O/ora/inference/streaming/trt_backend.py:63`); the authors' preset `"context": 131072` (`O/ora/playground/presets.py:8`, used by `serve_trt.sh`); we pass `--context 65536` to fit in 24 GB.


















![alt text](image-1.png)
