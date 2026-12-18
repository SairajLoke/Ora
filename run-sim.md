# Run the Ora BF16 sim: start, watch, record

Machine: 1× RTX 4090 (TRT, BF16). Run every block from the `Ora/` folder, in order.
This is the setup that ran `put_plastic_bottles_in_bin` seed 0 to success (6/6 bottles). Setup steps are in `problemsNfixes.md`.

## 0. Before you start

```bash
cd ~/Documents/ora-omni/Ora
quota -s                       # need ~1 GB free per recorded trial (mcap ~22 MB + .mjb scene ~260 MB + exports); hard limit 55 GB
nvidia-smi                     # GPU should be free (~22.7 GB is needed)
tmux ls                        # must say "no server running"; otherwise stop first (step 7)
```

## 1. Environment (every new terminal)

```bash
export UV_CACHE_DIR=$PWD/.cache/uv TMPDIR=/tmp OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       ABC_MJB_CACHE=$PWD/.cache/abc-scenes ABC_MJB_MAX_GB=3 ABC_PREFETCH=0 \
       TRT_LLM_DISABLE_LOAD_WEIGHTS_IN_PARALLEL=1
```

The variables:
- `ABC_*` keep the scene cache on disk and small, inside the 55 GB quota.
- `TRT_LLM_DISABLE_LOAD_WEIGHTS_IN_PARALLEL=1` loads the weights one at a time. Parallel loading runs out of memory on 24 GB.
- tmux passes these to every session it starts, but only if no tmux server is running yet.

## 2–3. Start everything: model server, sim station, web UI

```bash
scripts/playground.sh --engine trt --gpus 0 --trt-per-gpu 1 --precision bf16 --drafter none --context 65536 \
  --stations 1 --station-gpus 0 --max-clients 1 --no-prewarm --station-port 8800 --port 8780

tmux ls                        # expect: demo-trt-0, demo-station-0, demo-web
curl -s 127.0.0.1:18371/health # -> ok
```

- Wait for `Playground ready on 127.0.0.1:8780`, about 1–2 min while the model loads and warms up.
- The model server's log is `logs/demo-trt-0.log`.
- **Use `--trt-per-gpu 1`.** The default is 3 servers per GPU: on one 4090 all three run out of memory and restart forever, and the UI never comes up.
- Use `--context 65536`. At 16384 the run overflows (problemsNfixes #7).

Ports:

| Port | Serves |
|---|---|
| `8800` | Station (websocket) |
| `8801` | Station's live 3D view (viser) |
| `8780` | Full web UI |

## 4. Choose how to watch and record

The station accepts **one driver**, and the newest connection takes over. Do **not** open the full UI (`:8780`) while the suite is running, or it takes the station away from the suite. Use one of these two options.

### Option A (recommended): suite drives and records, browser only watches

1. Open the passive 3D view first: **http://127.0.0.1:8801**. It shows the live scene and doesn't take over the station.
2. Run the trial with recording on:

   ```bash
   RUN=$(date +%Y%m%d-%H%M)
   PYTHONPATH="$PWD:$PWD/ora/external/abc-rigor" envs/abc-sim/.venv/bin/python -m ora.playground.suite \
     outputs/abc/bf16-trt-$RUN --model 18371 --stations 8800 \
     --tasks '^put_plastic_bottles_in_bin$' --seeds 0 \
     --record outputs/recordings-$RUN
   ```

   - Takes about 4 min (768 chunks = 128 s of sim time, lockstep).
   - Change `--tasks` (a regex) or `--seeds` for other runs.
   - Use a new `RUN` each time: a re-run replaces the old `seed-XXX.mcap` in the same folder.
3. Follow progress from another terminal, if you like:

   ```bash
   watch -n 5 nvidia-smi
   tail -f outputs/abc/bf16-trt-$RUN/put_plastic_bottles_in_bin/seed-000.steps.jsonl | cut -c1-200
   ```

Result: `outputs/abc/bf16-trt-$RUN/<task>/seed-000.json` (status, reward) and `outputs/recordings-$RUN/<task>/seed-000.mcap`.

> I haven't tested `:8801` on its own here; the earlier runs were headless.
> If it stays blank, watch the run afterwards with the overlay video (step 5), or use Option B.

### Option B: the browser drives (live reasoning text in the UI) and records

Don't run the suite at the same time.

1. Open **http://127.0.0.1:8780**.
2. Pick the task, then press the **record** button under Robot / Scene (it turns red).
   - Chromium asks for a folder to save into.
   - Firefox downloads the file.
3. Start the episode. Every reset ends the file and starts a new one. A copy is also saved on this machine under `logs/recordings/`.

This path wasn't used in the earlier runs, and it isn't scored like the suite.

## 5. Turn the recording into video and timeline

```bash
REC=outputs/recordings-$RUN/put_plastic_bottles_in_bin          # Option B: the .mcap under logs/recordings/
E=$REC/seed-000_export
envs/abc-sim/.venv/bin/python ora/playground/tools/recording_export.py $REC/seed-000.mcap $E
envs/abc-sim/.venv/bin/python scripts/analysis/recording_timeline.py $E --draw-boxes
envs/abc-sim/.venv/bin/python scripts/analysis/reasoning_overlay.py $E      # add --speed 2 for 2x
xdg-open $E/reasoning_overlay.mp4
```

| File | What it is |
|---|---|
| `reasoning_overlay.mp4` | Cameras plus the reasoning chat panel, the current turn highlighted |
| `timeline.csv` | One row per turn: times, think/act, context kept and evicted |
| `reasoning.md` | Every reasoning turn |
| `boxes/` | Each turn's groundings drawn on the cameras |
| `*.mcap` | Opens in Foxglove |

## 6. Optional: save it in git

Outputs are gitignored. Copy the curated files into `experiments/bf16-4090/<task>_s<seed>/`, as in the existing example. Add the `.mcap` only with `git add -f`, and never commit the `.mjb`.

## 7. Stop everything

```bash
scripts/playground.sh --stop   # Ora's documented stop: Ctrl+C to each session, then closes it (never tmux kill-server)
nvidia-smi                     # GPU memory back to ~0
```

## If something goes wrong

| Symptom | Fix |
|---|---|
| `Disk quota exceeded` | `quota -s`; delete `.cache/abc-scenes/*.img/*.txt/*.tmp` (keep the `.so` and meta) and old `.mjb` files; `uv cache prune` |
| `requires N K/V tokens, capacity is 16384` | The server isn't on `--context 65536`; stop and restart step 2–3 |
| UI never comes up; `logs/demo-trt-*.log` show `CUDA out of memory` and `TRT_EXIT ... restarting` | More than one server per GPU: stop, then restart with `--trt-per-gpu 1` |
| Can't see the tmux session | `tmux -S /tmp/tmux-1003/default attach -t demo-trt-0` |
| Suite errors "station taken over" | A browser tab opened `:8780`; close it and rerun step 4A |
