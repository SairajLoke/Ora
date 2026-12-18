# Running Ora on the Addverb arms: what to build

**Rule:** `/home/interns/AddverbJEN6` is not edited. All new code goes in this repo, on `dev-real`, and uses AddverbJEN6's modules only by importing them.

## 1. What Ora needs from a robot

The model server only talks protocol v6 (`ora/robot/protocol.py`, `ora/robot/client.py`). The robot side does everything else. The reference implementation is `ora/playground/stations/yam_real.py`.

| | Ora expects |
|---|---|
| Observation | 3 RGB images in this order: head (`base_0_rgb`), left wrist, right wrist. Plus **state f32[20]**: per arm, grasp-site position xyz (3), rot6d = first 2 columns of its rotation matrix (6), and gripper (0 = open, 1 = closed). Left arm first. |
| World frame | The YAM cell: z up, table top at z = 0.75, arm bases at (0.2525, ±0.31, 0.75), base axes aligned. Training state range (`norm_stats.json`, q01..q99): left xyz 0.31..0.80 / −0.16..0.53 / 0.75..1.29; right 0.32..0.83 / −0.53..0.19 / 0.75..1.36. |
| Action | Chunk f32[5, 20], one row per 1/30 s. Position and rotation are **deltas from the anchor**, the state at capture time: `p = p_anchor + dp`, `R = dR · R_anchor`. Gripper is absolute in [0, 1]. Each delta is at most about ±0.1 m. |
| Timing | Pipelined: the observation is taken at the *start* of chunk k, and the model's answer is chunk k+1 (`action_start_offset_steps = horizon = 5`; the `pipeline` note in `station_server.py`). On this 4090 one action turn takes about 250 ms, longer than a 167 ms chunk, so run at playback speed 0.5–0.75 (Ora allows 0.25–1.0). During a reasoning turn (about 1.6 s) the arm holds. |
| Robot side | FK: joints → 20-D state (`yamctl.EefStateEncoder`). IK: chunk → 5 joint targets (`VirtualLeaderEefController`, or its compiled form `FastIK`). Then 30 Hz joint playback. |

## 2. What the Addverb station provides (read from code)

| | AddverbJEN6 |
|---|---|
| Joints | 7 per arm, from `get_joint_state().pos()`, in rad: index 0–5 are joints, index 6 is the gripper motor. Left = can1, right = can3. Commands are absolute positions via `set_joint_cmd`, at 250 Hz. |
| Gripper | −1.0824 = fully open, 0 = closed. The safe open position is −1.0 (`config/robot.yaml:40-41`). |
| Kinematics | No FK or IK is exposed. **Arm model: `/home/interns/Documents/ora-omni/addverb-arms/X5.urdf`** plus its 7 STLs, the only reference. It has 6 arm joints `joint1..joint6` (Addverb indices 0–5), real limits, and a TCP `grasp_link` 0.135 m along link6 x (z = approach, y = jaw travel). |
| Cameras | 3 USB cameras through OpenCV, 640×480, 30 fps, **BGR**. `camera_top` is rotated 180°. `camera_left`/`camera_right` are mapped to wrist cameras only in the π0.5 config; where they are physically mounted is unverified. |
| Safety | `TeleopPair` (`teleop_guard.py`): a jerk-limited tracker, reading filter, holds and aborts, and the bus monitor. `PolicyLeader` turns 30 Hz targets into a leader signal. Plus `home_arm`, `teardown_arm`/`disable_drives`, and the CAN `flock`. |
| Policy client | openpi protocol, 14-D joints only. `run_policy.check_server` refuses anything else (`run_policy.py:72-96`), **so `run_policy` cannot drive Ora.** |
| Env | Python 3.10 only (the binding is cp310), numpy 1.26.4. There is no mujoco or mink. |

### YAM (Ora's arm) vs X5 (ours)

YAM model: `ora/external/abc-rigor/abc_sim/models/assets/i2rt_yam/yam.xml`. X5 = ARX X5 (`<robot name="X5">`, likely from ARX's arx5-sdk). Both were compared in MuJoCo.

| | YAM | X5 |
|---|---|---|
| Joint axis layout (angles between consecutive axes) | 90/0/0/90/90 | identical |
| Upper arm / forearm | 0.264 / 0.252 m | 0.264 / 0.251 m |
| Grasp point from link6 | 0.1347 m | 0.135 m |
| Same joint angles → grasp point (301 poses) | — | 1.5 cm mean, 2.2 cm max apart, no base yaw |
| YAM home `[0, 1.047, 1.047, 0, 0, 0]` → grasp | (0.377, 0, 0.393) | (0.362, 0, 0.385), 1.6 cm apart |
| Joint ranges | j1 −2.62..3.05, j2/j3 0..3.67, j4/j5 ±1.57, j6 ±2.09 | j1 ±10 (placeholder), j2/j3 0..3.14, j4 ±1.57, j5 ±1.67, j6 ±1.57 |
| Gripper | 2 sliding fingers, 0–4.75 cm each | 1 rotary motor (index 6, −1.08..0 rad) |

- Same joint zeros and directions for j1–j5. This test doesn't confirm j6's direction (it spins about the approach axis and barely moves the grasp point); check it in W2.
- Reach is a bit smaller (j2/j3 to 3.14, j6 ±1.57): training poses near YAM's limits may be out of reach.
- The real difference is the gripper: it looks different in the images and grips differently.

## 3. What works without changes

- The model server, protocol v6, and `StreamingPolicyClient` (`ora/robot/client.py`). The client is plain asyncio + msgpack + PIL, so it runs on Python 3.10.
- **Camera size:** 640×480 scaled to 450×600 is the same 4:3 shape as the `abc-sim` preset the server already runs. No crop and no server change.
- Arm I/O and safety: import `make_arm`, `home_arm`, `PolicyLeader`, `make_guard_pairs`, `CameraCaptureThread`, `acquire_can_lock`, `learn_command_ids` and `teardown_arm`, as `run_policy.py` does.
- `VirtualLeaderEefController` and `FastIK` work with any hinge-joint MJCF that has a site (`controllers.py`, `yamctl.py`). They are not tied to YAM; only the model file is.

## 4. What to build

Each item gives what to do and why it's needed.

**W1. Addverb arm model (MJCF), built from `addverb-arms/X5.urdf`.**
- *Why:* Ora's state and actions are hand poses, and the IK and FK need a kinematic model. X5.urdf is the reference.
- *Do:*
  - Copy X5.urdf and its STLs into `ora/robot/addverb/` with the STLs under `meshes/`. The URDF references `meshes/*.STL`, but the source folder has them flat.
  - Convert to MJCF, with `grasp_link` → site `grasp_site`. Arm joints = `joint1..joint6`, which are Addverb indices 0–5. Index 6, the gripper motor, is not in the model.
  - Limits: X5 has j2/j3 0..3.14, j4 ±1.57, j5 ±1.67, j6 ±1.57. j1 ±10 is a placeholder. Tighten all of them against the min/max of the 13 `AddverbJEN6/runs/policy_*.npz` logs (any logged angle outside an X5 range means a convention mismatch, so stop and check), and against measured ranges with no self-collision or table contact.
  - Measure the TCP: 0.135 m is close to YAM's 0.1347, so it may have been copied rather than measured on our gripper.

**W2. Grasp-site orientation matching YAM.**
- *Why:* rot6d deltas only make sense if the Addverb site's axes mean what YAM's `grasp_site` axes mean (`yam.xml:109`: pos 0 0 0.1347, quat 1 0 0 −1). If the approach axis differs, every rotation the model sends is wrong.
- *Do:* check that X5 `grasp_link` (z = approach, y = jaw travel) matches YAM's site axes when the hand is in the same pose. If not, set the site `quat` to match.

**W3. Base placement in the Ora world (`ik_frame_origins`).**
- *Why:* the model was trained on states in the YAM cell's frame.
- *Do:*
  - Measure both Addverb base positions relative to the table.
  - Choose origins so that the reachable hand positions fall inside the training ranges in §1. YAM's home hand pose is L (0.46, 0.32, 1.11), R (0.41, −0.30, 1.13).
  - **Check the mounting.** `station.yaml` calls the followers "Top Left/Top Right". The controller assumes both arm bases are upright with aligned axes, differing only by translation (`controllers.py:398-400`). If the Addverb bases are rotated or hung upside down, the controller needs a base rotation per arm (a small subclass).

**W4. FK → 20-D state.**
- *Why:* `EefStateEncoder` is hard-wired to YAM joint and site names and gripper travel (`yamctl.py:479-500`).
- *Do:* write a small MuJoCo FK on the W1 model: site position + `xmat[:, :2].T` + gripper.
- *Check:* at 3 poses, the measured fingertip position is within 1 cm of the FK result.

**W5. IK: chunk → joint targets.**
- *Why:* Addverb only accepts joint targets.
- *Do:*
  - Build `VirtualLeaderEefController` with the W1 MJCF, `joint1..6` names, `grasp_site`, the W3 origins, and continuity 0.3, as in `YamKinematics`.
  - Use `FastIK` if mink 1.3.0 + daqp 0.12.0 + gcc are available. All three are present here (`yamctl.py:193`). Otherwise use mink, about 35 ms per chunk.
  - Seed each chunk with the previous chunk's last row (`yam_real.submit`).

**W6. Gripper mapping.**
- *Why:* the conventions differ, as given in §1 and §2.
- *Measured:* jaw gap 0.1 cm closed (q = 0), 8.2 cm open. YAM: 0.1 → 9.6 cm (`yam.xml:113,144`; Ora's g tracks the finger slide, so YAM gap ≈ 9.6·(1 − g) cm). Not measured further. We take the safer reading: 8.2 cm at the hard stop (−1.0824), and the gap linear in q. For any gap this commands the jaws more open than the other reading (−1.0) would, so a wrong guess leaves the gripper slightly looser, never tighter.
- *Do:* match the physical gap, so Ora's g gives the same opening as on YAM:
  - Addverb command from Ora: `gap = 9.6·(1 − g)` cm, then `q = −1.0824 · gap / 8.2`, then **clip to [`ADDVERB_GRIPPER_OPEN_POS`, 0]**.
    - `ADDVERB_GRIPPER_OPEN_POS` is the safe open limit from `config/robot.yaml` (−1.0, about 8% short of the hard stop). Read it from the config; don't hard-code it.
    - A wide-open request (g near 0) then stops at the safe limit, about 7.6 cm, and never drives the jaws into the hard stop.
  - Ora value from Addverb: `g = clip(1 − (8.2 · q / −1.0824) / 9.6, 0, 1)`.
- *Closing:* left as Addverb does it today (position control, kp 50, targets clipped to [−1.09, 0], speed-limited by the guard). No extra squeeze limit for now. Revisit later if needed (e.g. limit how far the target leads the measured position).

**W7. Cameras.**
- *Why:* Ora expects head + 2 wrist cameras in a fixed order, RGB.
- *Do:*
  - Confirm on the hardware that left/right are wrist cameras and which camera is the head view.
  - Convert BGR to RGB.
  - Resize 480×640 to 450×600.
  - Send them in the order head, left wrist, right wrist.
  - If they are side views rather than wrist views, expect worse behaviour: they are out of distribution.

**W8. Home pose.**
- *Why:* the model was trained starting from YAM's home pose. Addverb's home is all zeros, the folded rest pose, which is far from where Ora starts.
- *Do:* use YAM's home joint angles `[0, 1.047, 1.047, 0, 0, 0]` directly. On X5 they put the hand within 1.6 cm of YAM's home, and they're inside X5's limits. Adjust only if the W3 base placement needs it. Move there with the guard's slow engage before the first observation.

**W9. Bridge loop** (new script, e.g. `scripts/addverb/run_ora.py`).
- *Why:* nothing connects the parts above.
- *Do:*
  1. Connect the arms, cameras and guard the way `run_policy.py` does.
  2. Capture, FK → state, then `client.act`.
  3. IK the returned 5 rows, convert the grippers, and `PolicyLeader.set_target` at 30 Hz × speed.
  4. Take the next capture at the start of each chunk (pipelined).
  5. On a reasoning turn or a late chunk: hold, since PolicyLeader keeps the last target.
- Default `--dry-run`: everything runs and is logged, the arms hold.

**W10. Environment** (new `envs/addverb/` in this repo).
- *Why:* the binding needs Python 3.10; the IK needs mujoco + mink. Adding them to AddverbJEN6's `pixi.toml` would change that repo.
- *Do:*
  - Python 3.10 with numpy 1.26.4 (as the binding's env), opencv, pyyaml, click, websockets, msgpack, pillow, mujoco, mink 1.3.0, daqp 0.12.0.
  - `PYTHONPATH` = AddverbJEN6/src + pybind + Ora.
  - Verify that this mujoco/mink pair accepts numpy 1.26.

**W11. System** (admin, already flagged by `can_doctor`).
- Add `interns - rtprio 99` to `/etc/security/limits.d/`. The binding's CAN thread asks for SCHED_FIFO 95.

**Later: playground UI.** Wrap W4–W9 as a station adapter (`ora/playground/stations/addverb_real.py`) run by `station_server.py` in the W10 env. That gives the browser UI, live reasoning and MCAP recording for the real arms.

## 5. Order and tests

1. W10 env, then load X5.urdf in MuJoCo (W1). Check FK against tape-measured poses (W4) and set the site axes (W2). No motors run in this step.
2. W3 base measurement. Run IK round trips offline (FK → small delta → IK → FK); the error should be under 5 mm.
3. Dry run (W9 `--dry-run`): real cameras and state, the model answering, the IK targets logged, arms holding. Check that the targets stay within the limits and move smoothly.
4. One arm, `--speed-scale 0.25`, at the W8 home pose, with a simple prompt. Hand on the e-stop.
5. Both arms, then raise the speed.

## 6. Open questions to check on the hardware

- Where the cameras are mounted: wrists or sides?
- Arm mounting orientation, and the base positions relative to the table.
- Is the X5 TCP (0.135 m along link6 x) at the centre of our fingertip pads?
- j6 direction: rotate j6 by a small positive angle on the real arm and check that the hand turns the same way as YAM's would.
- X5 accuracy on our arm: touch a known point with the real arm and compare with X5 FK (W4 check).
- Real joint ranges without self-collision or table contact.
- The leaders (can0/can2) don't answer. That only matters for teleop and data collection.
- Embodiment gap: the model was trained on YAM. Expect weak results until it is fine-tuned on Addverb data. The dataset has no hand poses, so fine-tuning needs the W4 FK run offline.
