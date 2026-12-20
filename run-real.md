# Run Ora BF16 on the Addverb X5 arms

Machine: one RTX 4090 (TRT, BF16), with the Addverb arms on CAN on the same PC. Branch `dev-real`.
Start three terminals **in this order**: Ora model server, then the adapter, then Addverb's policy loop. Each must be up before you start the next.

```
Addverb run_policy (30 Hz loop, cameras, safety guard, homing)
   │  ws://localhost:8766   (Addverb's own protocol: state + 3 images → joint targets)
   ▼
scripts/addverb/ora_server.py   (adapter: joints ↔ Ora's hand poses, FK/IK)
   │  ws://127.0.0.1:18371  (Ora's streaming protocol)
   ▼
Ora TRT server (BF16, preset abc-sim)
```

The AddverbJEN6 folder is used as-is: nothing in it is changed.

## 0. Before you start

- Arms powered, e-stop within reach, workspace clear.
- Check the drives (from `~/AddverbJEN6`):

  ```bash
  cd ~/AddverbJEN6
  LD_LIBRARY_PATH=/home/interns/Documents/addverb-libs pixi run doctor can1 can3
  ```

  Both followers must answer with no fault latched. If a fault is latched (for example code 13, comm lost after a run that crashed), support the arms, power-cycle them and run doctor again.
- GPU free: `nvidia-smi` (the model needs about 22.7 GB).

## Terminal 1: Ora model server

```bash
cd ~/Documents/ora-omni/Ora
TRT_LLM_DISABLE_LOAD_WEIGHTS_IN_PARALLEL=1 scripts/export/serve_trt.sh \
  --gpu 0 --preset abc-sim --precision bf16 --drafter none --context 65536
```

- Wait for `STARTUP_WARMUP`, about 1–2 minutes. Check with `curl -s 127.0.0.1:18371/health`, which should print `ok`.
- `--preset abc-sim` fixes the camera shape at 3 × 450×600. The adapter resizes Addverb's 480×640 frames to this.
- `TRT_LLM_DISABLE_LOAD_WEIGHTS_IN_PARALLEL=1` loads the weights one at a time. Loading in parallel runs out of memory on 24 GB.
- It does not touch the arms. You can leave it running between runs.

## Terminal 2: adapter (Ora ↔ Addverb)

```bash
cd ~/Documents/ora-omni/Ora/envs/addverb
pixi run python ../../scripts/addverb/ora_server.py --verbose --playback-speed 0.65 --arm left
```

- It listens on `ws://127.0.0.1:8766` and connects to Ora on the first request. Wait for its `Ora adapter on ws://127.0.0.1:8766 -> Ora at …` line.
- Every turn it:
  - turns the measured joints into Ora's 20-number state: hand position, rotation and gripper per arm, with the bases at (0.2525, ±0.35, 0.75) in Ora's frame and the tool center 0.19 m past joint 6;
  - sends that state with the 3 camera images to Ora and prints Ora's reasoning;
  - turns Ora's 5 hand-pose rows into joint targets with IK, stretches them in time by `--playback-speed`, holds rows below the table at table + 0.9 cm, and pads the reply to 300 rows.
- **No safety checks** (removed 2026-12-20): nothing stops the arm on table or arm contact except the e-stop and `h`. Rows Ora asks below the table are held at table + 0.9 cm.
- At the start it replies with the home pose (`HOME_Q`) until the driven arms are within 0.05 rad of it, and only then asks Ora. This means Ora never plans while the arm is still rising.
- Flags:

  | Flag | Meaning |
  |---|---|
  | `--playback-speed` | 0.25–1.0. How fast Ora's chunk is played: 0.65 means each 5-row chunk (167 ms) is played over 8 steps (0.27 s), just longer than one Ora turn (~0.23 s); above ~0.72 the arm stops and goes. It must match `--infer-every` in terminal 3 (see the table below). |
  | `--arm left\|right\|both` | Which arms Ora drives. Use the same value in terminal 3. |
  | `--verbose` | Prints each turn's reasoning and the chunk size (cm / degrees per row). |
  | `--prompt` | Fallback task text. Normally the prompt comes from terminal 3. |
  | `--ora` | Ora server URL (default `ws://127.0.0.1:18371`). |

- Each run's log goes to `Ora/outputs/addverb/ora_turns_<time>.npz` (gitignored).

## Terminal 3: Addverb policy loop (moves the arms)

```bash
cd ~/AddverbJEN6
LD_LIBRARY_PATH=/home/interns/Documents/addverb-libs pixi run policy --url ws://localhost:8766 \
  --arm left --speed-scale 0.22 --execution latest --infer-every 8 --blend-steps 0 \
  --starve-timeout 8 --prompt "<task, e.g. pick up the red cup and put it in the bin>"
```

- Addverb's own 30 Hz loop:
  - reads the joints and the three cameras (top, left, right);
  - sends them to the adapter;
  - plays the joint targets that come back through its guard on velocity, acceleration and jerk.
- It homes the arms at the start and at the end.
- **Engage:** on the first reply it slowly brings the arm to the first target, which takes about 6–8 s at speed-scale 0.22, and only then starts playing.
- Flags:

  | Flag | Meaning |
  |---|---|
  | `--arm` | Same value as the adapter's `--arm`. Arms you don't drive are held stiff at home. |
  | `--speed-scale` | Scales Addverb's guard limits and the engage speed. Lower means slower and safer. |
  | `--execution latest` | Always follow the newest reply. |
  | `--infer-every` | How many 30 Hz steps between requests. Set it to `round(5 / playback-speed)`: 0.25 → 20, 0.3 → 17, 0.5 → 10, 0.65 → 8. Otherwise a backlog builds up or the arm waits. |
  | `--blend-steps 0` | No blending between replies. The adapter already joins them smoothly. |
  | `--starve-timeout` | Extra seconds Addverb waits for a reply before holding the arms. The first Ora turn can take about 7 s, so use 8. Don't go above about 9, because 300 rows last 10 s. |
  | `--prompt` | The task for Ora. |
  | `--dry-run` | Talks to the adapter but doesn't play the replies. It still homes at the start and end. Ora escalates because the arm never moves, so the adapter refuses after a few turns; that's expected. |

- Keys while it runs:

  | Key | Action |
  |---|---|
  | space | Freeze (hold the arms) |
  | `r` | Resume (also after a `STARVED` hold) |
  | `p` | Pause |
  | `h` or `q` | Home and disable. **Use this to stop**, not Ctrl+C. |

- At the end Addverb writes `runs/policy_<time>.npz`, homes the arms and disables them.

### Optional: terminal 3 with a head-camera recording

Same loop, same flags, plus a 30 fps recording of `camera_top`. `pixi run policy` above still works as before; use this only when you want a video.

```bash
cd ~/AddverbJEN6
LD_LIBRARY_PATH=/home/interns/Documents/addverb-libs pixi run python \
  ~/Documents/ora-omni/Ora/scripts/addverb/run_policy_rec.py --url ws://localhost:8766 \
  --arm left --speed-scale 0.22 --execution latest --infer-every 8 --blend-steps 0 \
  --starve-timeout 8 --prompt "<task>"
```

- Writes `Ora/outputs/reasonings/<prompt>_<mmDD_HHMM>.mp4` (+ `.times`), next to the adapter's reasoning `.txt`.
- Afterwards, the video with Ora's reasoning beside the camera:

  ```bash
  cd ~/AddverbJEN6
  pixi run python ~/Documents/ora-omni/Ora/scripts/addverb/run_policy_rec.py --make-video
  ```
  → `<prompt>_<mmDD_HHMM>_overlay.mp4` for the newest recording. Add a recording's `.mp4` path after `--make-video` for an older one.
- AddverbJEN6 is only imported, not changed: the script wraps its camera class to read `camera_top`'s latest frame.

## Driving the right arm or both

Change `--arm` in **both** terminal 2 and terminal 3 to `right` or `both`. Do one right-arm-only run first to check that left and right are the right way round.

## Stopping

1. Press `h` in terminal 3 and wait until the arms are home and disabled.
2. Ctrl+C in terminal 2 (the adapter).
3. Ctrl+C in terminal 1 (the Ora server), or leave it running for the next run.

## If something goes wrong

| What you see | Cause and fix |
|---|---|
| `SAFETY: …` in terminal 2, arms held | A planned move failed a check. Press `h`, look at the printed row and limit, and restart terminals 2 and 3. |
| `STARVED`, arm doesn't move | A reply came too late (usually the first turn). Press `r`, or raise `--starve-timeout` (at most about 9). |
| Heartbeat errors right at the start | Drives latched a fault after a crashed run. Support the arms, power-cycle them and run `pixi run doctor can1 can3`. |
| Waits at "start pose … waiting" | The arm can't reach within 0.05 rad of home. Check the arm and the doctor output. |
| Grasps stop short or press into the table | The tool center offset (0.15 m in `ora/robot/addverb/x5_arm.xml`, `grasp_site`) is wrong. Measure it and edit it there. |
