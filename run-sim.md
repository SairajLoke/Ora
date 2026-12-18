# Run the Ora BF16 sim: start, watch, record

Machine: 1× RTX 4090 (TRT, BF16). Run every block from the `Ora/` folder, in order.
This is the setup that ran `put_plastic_bottles_in_bin` seed 0 to success (6/6 bottles). Setup steps are in `problemsNfixes.md`.

## 0. Before you start

```bash
cd ~/Documents/ora-omni/Ora
quota -s                       # need ~1 GB free per recorded trial (mcap ~22 MB + .mjb scene ~260 MB + exports); hard limit 55 GB
nvidia-smi                     # GPU should be free (~22.7 GB is needed)
tmux ls                        # if ora-trt / abc-* sessions exist, stop them first (step 7)
```

## 1. Environment (every new terminal)

```bash
export UV_CACHE_DIR=$PWD/.cache/uv TMPDIR=/tmp OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       ABC_MJB_CACHE=$PWD/.cache/abc-scenes ABC_MJB_MAX_GB=3 ABC_PREFETCH=0
```

## 2. Model server (TRT, BF16)

```bash
tmux new -d -s ora-trt "cd $PWD && TRT_LLM_DISABLE_LOAD_WEIGHTS_IN_PARALLEL=1 scripts/export/serve_trt.sh \
  --gpu 0 --preset abc-sim --precision bf16 --drafter none --context 65536 2>&1 | tee -a logs/ora-trt.log"

tail -f logs/ora-trt.log       # wait for "STARTUP_WARMUP turns=" (a few minutes), then Ctrl+C
curl -s 127.0.0.1:18371/health # -> ok
```

- Use `--context 65536`. At 16384 the run overflows (problemsNfixes #7).
- Start the server from here, not from playground.sh. Its tmux command drops `TRT_LLM_DISABLE_LOAD_WEIGHTS_IN_PARALLEL`.

## 3. Sim station + web UI, with the 3D view on

This is the same command as the scoring run, minus `--no-view`.

```bash
scripts/playground.sh --prefix abc --model ws://127.0.0.1:18371 --stations 1 --station-gpus 0 --max-clients 1 \
  --no-prewarm --station-port 8800 --port 8780

tmux ls                        # expect: ora-trt, abc-station-0, abc-web
```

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
scripts/playground.sh --stop --prefix abc
tmux kill-session -t ora-trt
nvidia-smi                     # GPU memory back to ~0
```

## If something goes wrong

| Symptom | Fix |
|---|---|
| `Disk quota exceeded` | `quota -s`; delete `.cache/abc-scenes/*.img/*.txt/*.tmp` (keep the `.so` and meta) and old `.mjb` files; `uv cache prune` |
| `requires N K/V tokens, capacity is 16384` | The server isn't on `--context 65536`; restart step 2 |
| Can't see the tmux session | `tmux -S /tmp/tmux-1003/default attach -t ora-trt` |
| GPU still ~22 GB after step 7 | The TRT server outlived its tmux: `nvidia-smi --query-compute-apps=pid,process_name --format=csv`, then `kill <pid>` |
| Suite errors "station taken over" | A browser tab opened `:8780`; close it and rerun step 4A |
