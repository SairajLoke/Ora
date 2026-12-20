# CLAUDE.md: context for working on this repo (Ora on one RTX 4090, then on the Addverb arms)

This file is for Claude Code sessions. It records what has been done, how things fit together, and the rules to follow.

## Goal
Run Amazon-FAR's **Ora** (a 9B Qwen3.5-based model that streams reasoning text and bimanual end-effector actions) with the **BF16** weights:
1. In its ABC MuJoCo sim on this PC. **Done.** See `run-sim.md`.
2. On the real **Addverb X5 arms** on the same PC. **Working end to end** ("a bit slow but fine"). See `run-real.md`.

Next: write `results.md`, a write-up of the results.

## Machine
- Ubuntu 26.04, one RTX 4090 (24 GB, sm_89), 59 GB RAM, user `interns`.
- **No sudo.** Install everything in user space with pixi or uv.
- 55 GB disk quota: check with `quota -s`.

## Rules (from the user; follow them strictly)
- **Never run anything that touches the arms or CAN** (the policy loop, doctor, homing, dry runs). Give the user the commands and let them run them.
- **Never change anything in `/home/interns/AddverbJEN6`.** Only read it or import from it.
- **Git:**
  - Sim work goes on `dev-sim`; Addverb work goes on `dev-real`. **Never commit to `main`.**
  - The git identity is set for this repo only.
  - The user pushes manually (`git push origin dev-real`). Don't store credentials.
- **Never commit:**
  - Addverb files: the URDF, the STL meshes, anything copied from Addverb. The local copy in `ora/robot/addverb/x5/` is excluded through `.git/info/exclude`.
  - Recordings and results (`outputs/`, `.mjb`, `.npz`). Ask each time.
- **Ask before copying the user's files into a repo.**
- **Explain what you are about to change before you edit.** The user often interrupts to ask "what are you changing".
- Update `problemsNfixes.md` only once something works end to end.
- Keep operations simple: use the documented commands, with no custom kill steps.
- Keep answers short when the user asks for "2 lines" or "3 lines".
- Treat the user's email and personal details as private.

## Layout
- `/home/interns/Documents/ora-omni/Ora`: this repo (the user's fork; `origin` = github SairajLoke/Ora).
- `/home/interns/AddverbJEN6`: Addverb's own control stack, which is read-only for us. It provides `run_policy` (`pixi run policy`), `pixi run doctor`, and the inference protocol.
- `/home/interns/Documents/ora-omni/addverb-arms`: `X5.urdf` and the meshes. This is the **only** reference for the arm. Ignore the URDF bundled in the `.so`.
- `/home/interns/Documents/addverb-libs`: the Ubuntu 22.04 `.so` files that Addverb's binding needs (libkdl_parser and its dependencies). Run Addverb with `LD_LIBRARY_PATH=/home/interns/Documents/addverb-libs`.

## Git state (branch `dev-real`, not pushed)
- `7e7deb3`: `addverb-integration.md` (the plan; its W8 section still lists the wrong start pose).
- `f4d961e`: `scripts/addverb/ora_server.py`, `envs/addverb/pixi.toml`/`pixi.lock`, `ora/robot/addverb/x5_arm.xml`, `__init__.py`, and `problemsNfixes.md` #12 (the lib fix).
- `b7b0173`: `run-real.md`, and the TCP moved to 0.15 m.
- `dev-sim` (on GitHub) holds the sim work. An old `dev` branch is still on GitHub.
- Open question: `x5_arm.xml` contains numbers derived from the URDF. Ask the user whether it may go to GitHub.

## Sim (done)
- Runs on TRT-LLM with BF16 (FP8 needs ≥ SM90). The command is in `run-sim.md`.
  - Use `--trt-per-gpu 1` and `--context 65536`.
  - Set `TRT_LLM_DISABLE_LOAD_WEIGHTS_IN_PARALLEL=1`. Without it, loading runs out of memory on 24 GB: the peak is about 19.9 GiB and it settles at about 17.9 GiB.
  - Keep the scene cache on disk and small: `ABC_MJB_CACHE=$PWD/.cache/abc-scenes`, `ABC_MJB_MAX_GB=3`, `--no-prewarm`.
- Result: `put_plastic_bottles_in_bin`, seed 0 → **success (6/6 bottles)**. The first recorded episode, analysis tools and overlay video are on `dev-sim` (commit `09dc525`).
- Problems and fixes are in `problemsNfixes.md` (#1–#11 for the sim).

## Real arms: how it works
```
Addverb run_policy (30 Hz, cameras, guard, homing)  --ws :8766-->  scripts/addverb/ora_server.py (adapter)  --ws :18371-->  Ora TRT server
```
- **Ora protocol v6.**
  - State: f32[20] = per arm, `grasp_site` xyz in Ora's frame, rot6d (= `xmat[:, :2].T`) and gripper (0 open … 1 closed).
  - Actions: 5 rows × 20 per turn, 30 Hz, given as deltas from the observed pose. Row 0 is already 2–5 cm ahead of that pose.
  - Cameras are fixed by `--preset abc-sim` at 3 × 450×600.
- **Addverb protocol** (openpi-style msgpack).
  - State: 14 joints (6 + gripper per arm). Images: `camera_top` (rotated 180°), `camera_left`, `camera_right`, all 480×640.
  - Followers: can1 = left (arm 0), can3 = right (arm 1). Leaders: can0, can2.
- **What the adapter does each turn** (`ora_server.py`):
  1. Snaps the joints to their limits (within 0.03 rad).
  2. Computes FK with `x5_arm.xml` to build Ora's state.
  3. Calls Ora.
  4. Runs IK (`VirtualLeaderEefController` / FastIK, continuity_cost 0.3; it has no `control_dt` argument).
  5. Maps the grippers.
  6. Stretches the rows in time by `--playback-speed`.
  7. Ramps from rest at ≤ 0.5 rad/s.
  8. Runs the safety checks.
  9. Pads the reply to **300 rows**.
- **Safety checks:**
  - joint limits;
  - ≤ 0.1 rad step per row;
  - workspace box x 0.15–1.00, y ±0.60, z grasp floor–1.40;
  - grasp floor 0.765, wrist floor 0.79 (link5 and link6);
  - hand separation: grasp ≥ 0.10, wrist ≥ 0.12.

  On a failure it prints `SAFETY: …`, closes the connection, and Addverb holds the arms.
- **Start:** replies with `HOME_Q` until the driven arms are within 0.05 rad of it, then asks Ora. This avoids planning while the arms are still rising. On the real run it reached that point after 6.6 s.
- Why 300 rows: Addverb's `save_log` does `np.stack` over the chunks, so every chunk must be the same length. Variable lengths made it crash before homing and disabling, and the drives latched comm-lost fault 13.
- **Geometry** (measured by the user):
  - Bases 0.70 m apart, parallel, facing forward, about 1 cm above the table.
  - Ora's base origins: (0.2525, ±0.35, 0.75). Safety FK uses the true base z of 0.76.
- **TCP:** `grasp_site` sits on joint 6's axis. It is **0.15 m** past joint 6, changed from the URDF's 0.135. Neither value has been measured on the real gripper.
- **Gripper mapping:**
  - `q = clip(-1.0824*9.6*(1-g)/8.2, -1.0, 0)`
  - The motor's fully open position is -1.0824 (8.2 cm). Ora's fully open gripper is 9.6 cm.
- **Pacing:**
  - `--infer-every` must be `round(5/playback_speed)`: 0.25 → 20, 0.3 → 17, 0.5 → 10.
  - `--starve-timeout 8`: the first Ora turn takes about 6.7 s with a long prompt. Keep it at or below about 9, since 300 rows last 10 s.
- The working commands are in `run-real.md`. Typical settings: `--playback-speed 0.3`, `--speed-scale 0.22`, `--infer-every 17`, `--arm left`.

## Real-arm runs so far (data for results.md)
- Adapter logs: `outputs/addverb/ora_turns_<time>.npz` (gitignored).
  - Keys: `t`, `measured`, `state`, `chunk`, `joint_rows`, `targets`, `pad`, `ora_ms`, `refused`, `reasoning`.
- Addverb logs: `~/AddverbJEN6/runs/policy_<time>.npz`.
- Runs on 2026-12-18 (left arm): 20:32, 20:35, 20:37, 20:43, 20:45. Each has a matching adapter log and Addverb log.
- **What happened, in order:**
  1. **`camera_shapes` crash at start.** Ora's client wants `[h, w, 3]`, so `start()` failed. Fix: stop sending it and check against the hello message instead.
  2. **Step-cap refusals.** Ora's row 0 is ahead of the arm's actual pose, so the first steps from rest were too big. Fix: the ramp.
  3. **Dry runs escalate.** The arm never moves, so Ora asks for ever larger moves (up to 18 cm) until the safety checks refuse. That is expected in a dry run.
  4. **Backlog.** It grew when `--infer-every` didn't match the playback speed. Fix: set the flag correctly.
  5. **Crashed teardown.** Variable-length chunks crashed Addverb's `save_log` before it homed and disabled the arms, and the drives latched fault 13. Fix: 300-row replies. Confirmed: the log was written, and both arms homed and disabled.
  6. **Ora asked during engage.** Refusals of 0.104 and 0.173 rad. Fix: wait until the arms are at home. Confirmed on the real run.
  7. **Last run STARVED.** The first turn took 6.7 s against a 6.57 s limit. Fix: `--starve-timeout 8`, or press `r`.
- Ora's reasoning and bounding-box grounding looked good. Overall the system is working but slow.

## Open items
- Measure the real TCP offset.
- Do a first right-arm-only run to check that left and right aren't swapped. Then run both arms.
- Fix the start pose in W8 of `addverb-integration.md`.
- Optionally use 600-row replies to allow a longer starve timeout.
- Write `results.md`. The user wants it written from this context; the untracked `image.png` and `image-1.png` in the repo root are the user's own images, probably for it.

## Envs
- `envs/addverb` (pixi): Python 3.10, numpy 1.26.4, opencv 4.11, mujoco 3.17.0 (4.x needs Python ≥ 3.11), mink 1.3.0, daqp 0.12.0, websockets, msgpack.
  - Activation sets `LD_LIBRARY_PATH` to the Addverb libs and `PYTHONPATH` to AddverbJEN6 `src`/`pybind` plus the repo.
- `envs/trtllm`, `envs/abc-sim`: the sim and model server, set up by `scripts/playground_setup.sh --trt --precision bf16 --skip-drafter`.
