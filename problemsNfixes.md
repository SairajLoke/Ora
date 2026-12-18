# Problems and fixes: running Ora on a single RTX 4090

This is a log of the problems we hit while setting up Ora's ABC simulation with the **BF16** policy, and how each one was solved. It is meant to help anyone repeating the setup on similar hardware.

**Machine:** 1× RTX 4090 (24 GB, Ada, sm_89), 59 GB RAM (`/dev/shm` = 30 GB), 24 cores, Ubuntu, NVIDIA driver 620 (CUDA 13.5). No sudo, and no CUDA toolkit (`nvcc`) installed.
**Backend:** TensorRT-LLM (the Ora authors measured BF16 loading on a 24 GB RTX 4090 with it: `envs/trtllm/README.md`).
**Branch:** all our changes are on `dev`. `main` is identical to upstream.

---

## Solved

### 1. Model download fails: "Invalid rev id" (HTTP 404)
- **Symptom:** `logs/setup-models.log` shows `Revision Not Found ... Ora-BF16/revision/0404873d...`.
- **Cause:** `scripts/playground_models.py` pins each Hugging Face repo to an exact commit. On 2026-12-15/16, Amazon-FAR squashed the history of all six Ora model repos, so those commits no longer exist. The model page still works and `main` resolves; only the pinned commit IDs return 404. Upstream GitHub still has the dead pins.
- **Fix (commit `993cd7b`):** repin all six components to their current Hub `main` commits. To check the current ones:
  ```bash
  curl -s https://huggingface.co/api/models/Amazon-FAR/Ora-BF16 | python3 -c "import json,sys; print(json.load(sys.stdin)['sha'])"
  ```
- **Check:** `.cache/models/policy/model.safetensors` is 18,882,890,968 bytes and all 12 policy files are present.

### 2. Sim assets silently not installed after another step fails
- **Symptom:** setup printed `models: FAILED` and `ora: ok`, but `assets` and `mjshare` never ran.
- **Cause:** `playground_setup.sh` only starts `assets` and `mjshare` if every step before them succeeded. One failed step (here, the model download) skips them without a message.
- **Fix:** rerun setup once the failure is fixed; it is idempotent. To install the sim side on its own, run it alongside other steps with a separate log dir:
  ```bash
  AGENT_UI_LOGS=$PWD/logs/station-only scripts/playground_setup.sh --station-only
  ```

### 3. No sudo: setup wants to `apt-get install ffmpeg`
- **Cause:** setup's `tools()` step calls `sudo apt-get` for anything missing. Here only the `ffmpeg` binary was missing (gcc, git, tmux, EGL, Vulkan, glib and libavutil were already installed).
- **Fix:** install it in user space with pixi. `~/.pixi/bin` is on PATH, so setup finds it and skips apt:
  ```bash
  pixi global install ffmpeg
  ```

### 4. TRT env download crawls at about 2–3 MB/s (about 20+ min for about 3 GB)
- **Symptom:** `uv sync` for `envs/trtllm` showed about 50 "parallel" downloads, but the total was about 2.5 MB/s. Hugging Face on the same network gave 143 MB/s.
- **Cause:** the PyPI CDN (`files.pythonhosted.org`) caps each connection at about 2–3 MB/s. uv sends all its downloads over **one HTTP/2 connection** (only 4 sockets were open), so they all share that one cap. More CPU threads or a higher `UV_CONCURRENT_DOWNLOADS` don't help. Opening more connections does: 8 range requests got 16.5 MB/s total.
- **Fix:** fetch the slow wheels with `aria2c` using 16 connections per file, verify them against `uv.lock`, install them offline, then let `uv sync` finish from its cache. **3.0 GB in 39 s (about 77 MB/s).**
  ```bash
  pixi global install aria2
  # list of the pending wheels: "<name> <version> <sha256> <url>" read from envs/trtllm/uv.lock
  awk '{print $4"\n  checksum=sha-256="$3}' pending.txt > aria.txt
  aria2c -i aria.txt -j 21 -x 16 -s 16 -k 4M --file-allocation=none -d wheels/
  # independent hash check against the lockfile
  (cd wheels && awk '{n=$4; sub(/.*\//,"",n); print $3"  "n}' ../pending.txt | sha256sum -c --quiet)
  # stop the slow uv sync first, then install by name (not by path) so uv sync treats them as index installs
  uv pip install --python envs/trtllm/.venv/bin/python --no-index --find-links wheels/ --no-deps $(awk '{print $1"=="$2}' pending.txt)
  scripts/playground_setup.sh --trt --precision bf16 --skip-drafter   # finishes in seconds
  ```
  Leave out musllinux wheels when building the list. Install by `name==version`: installing a wheel by file path records a `file://` URL, and `uv sync` then reinstalls (re-downloads) it.

### 5. Setup's `import tensorrt_llm` check fails: "Decoding operators failed to load"
- **Symptom:** `logs/setup-trt.log` shows an `AssertionError` in `tensorrt_llm/deep_gemm/__init__.py` `_find_cuda_home`, followed by `ImportError`.
- **Cause:** TensorRT-LLM needs a CUDA home on import. It looks at `CUDA_HOME`, then `nvcc`, then `/usr/local/cuda`, and this machine has none of them. The launch scripts (`playground.sh`, `serve_trt.sh`) already set `CUDA_HOME` to the venv's own CUDA 13 wheels, but setup's check didn't. Amazon's machines have `/usr/local/cuda`, so they never hit this.
- **Fix (commit `889738c`):** setup now uses the same default: `CUDA_HOME=${CUDA_HOME:-envs/trtllm/.venv/lib/python3.12/site-packages/nvidia/cu13}`.
- **Check:** `tensorrt_llm 1.3.0rc25 | torch 2.12.0+cu130 | NVIDIA GeForce RTX 4090 (8, 9)`. **No CUDA toolkit install is needed for the TRT path.**

### 6. First trial crashes: `OSError: [Errno 122] Disk quota exceeded`
- **Symptom:** the suite failed writing `errors.jsonl` and `seed-000.json` after about 200 chunks, while `df` showed 777 GB free.
- **Cause:** the `interns` account has a **per-user quota** (50 GB soft, 55 GB hard; check with `quota -s`), shared with everything else in the home directory. The station's scene cache grew to **8.4 GB in one trial**, because after each reset it compiles the next seed and every Robot-panel variant in the background (`ABC_PREFETCH`, on by default, about 270–500 MB per scene).
- **Fix:**
  ```bash
  scripts/playground.sh --stop --prefix abc
  find .cache/abc-scenes -maxdepth 1 -type f \( -name "*.img" -o -name "*.txt" -o -name "*.tmp" \) -delete   # keep libmjshare-*.so, meta/
  UV_CACHE_DIR=$PWD/.cache/uv uv cache prune          # partial downloads, 1.9 GB here
  export ABC_PREFETCH=0 ABC_MJB_MAX_GB=3               # before restarting the station
  ```
  This went from 56.3 GB to 46.1 GB, and the disk stays flat during trials afterwards. Most of `.cache/uv` is hard links shared with the venvs, so deleting it saves little.

### 7. Trial dies at about chunk 200: `text graph requires 16895 K/V tokens, capacity is 16384`
- **Cause:** with a 16k context the attention cache filled up. The suite gets this back as a `backend_error`, not as `token_limit`, so it **retries the trial up to 3 times**, and every retry fails the same way (decoding is deterministic).
- **Why context grows:** each turn appends one observation (about 980 tokens: 3 images + state). On action turns it is evicted after decoding (the 24 linear-attention layers keep a fixed-size summary). On reasoning turns the observation and the text **stay** (about 1k tokens each). So context ≈ number of reasoning turns × 1k, and the model decides when to reason.
- **Fix:** serve with **`--context 65536`**. Only 8 of the 32 layers keep K/V: 8 × 2 × 4 heads × 256 × 2 B = **32 KiB per token**, so 64k adds about 1.5 GB over 16k. The GPU totals **22.7 GB of 24.5** with the sim. That allows about 65 reasoning turns; the bottle task used 15–16 (peak 14.9k). The authors' 131k (+3.5 GB) would not leave room for the sim.

---

## Known pitfalls, handled up front (from reading the code before running)

### 8. "BF16/FP8 need Hopper or Blackwell" (docs) vs our Ada 4090
- Only `--precision mixed` (NVFP4) is hard-blocked to Blackwell (`scripts/playground.sh:215`, `serve_trt.sh`).
- **TRT on sm_89 runs BF16 only:** `--decoder-weights fp8` is refused below SM90 (`scripts/serve_qwen35_trt_streaming.py:280`). Hopper-only kernels (PDL, single-row GEMM) switch off by themselves, and `pdl.py` sizes tiles to the 99 KB shared memory per block.
- FP8 on a 4090 is only possible through **SGLang** (`--quantization fp8`). There, set `OMNI_ATTENTION_BACKEND=triton`, because the default FA3 attention is SM90-only. SGLang also needs an `nvcc`.

### 9. BF16 barely fits in 24 GB
- The weights are 18.9 GB. The authors measured parallel weight loading running out of memory on a 4090. We use `TRT_LLM_DISABLE_LOAD_WEIGHTS_IN_PARALLEL=1`: about 19.8 GB after loading, 22.7 GB with a 64k context and the sim.
- **`playground.sh` does not pass that variable to the TRT server** (its tmux command builds the env explicitly, `scripts/playground.sh:270`). → Start the server with `serve_trt.sh` (it `exec`s in our shell) and point the station at it with `--model`.
- `--drafter none` saves memory. A TRT engine fixes the camera shapes at launch, so the preset must match the station (`abc-sim` = 3×450×600).

### 10. Long tasks need more context
- In `ora/playground/suites/abc_crank.json`, 25 tasks get 768 chunks (128 s of sim time). Four get 2304 chunks: `sort_nuts_and_bolts`, `sort_lego_blocks`, `multi_drawer_search`, `set_up_chess_pieces_on_board`. More reasoning turns mean more context (see 7), so expect `token_limit` on these.

### 11. The scene cache defaults to RAM
- The default is `/dev/shm/abc-mjb` (RAM-backed, 30 GB here), with a 450 GB cap clamped to 90% of the filesystem. Prewarm is on by default and compiles about 500 GB of scenes for 8×H200 nodes. → Keep the cache on disk (`ABC_MJB_CACHE=$PWD/.cache/abc-scenes`), use `--no-prewarm`, and see 6 for the cap and prefetch settings.

---

## Addverb arms (branch `dev-real`)

### 12. Addverb binding won't import on Ubuntu 26.04: `libkdl_parser.so.1d: cannot open shared object file`
- **Symptom:** in `/home/interns/AddverbJEN6`, `pixi run check-binding` fails with an `ImportError`. (`pixi run doctor` passes because it never imports the binding.)
- **Cause:** the binding (`pybind/*.so`, cp310) was built on Ubuntu 22.04. It needs `liborocos-kdl.so.1.5` (already installed on this machine) and `libkdl_parser.so.1d` (missing). kdl_parser in turn needs tinyxml, `libtinyxml2.so.9`, `liburdfdom_model.so.3.0`, `librosconsole.so.3d` and `liburdf.so.1d`. Ubuntu 26.04's apt doesn't have those versions. `setup_station.sh` only runs on 22.04 (`--force-os` skips the check, but apt still fails and it needs sudo), and conda/robostack libraries have different sonames.
- **Fix (no sudo, AddverbJEN6 untouched):** we downloaded the 22.04 (jammy) `.deb`s from `archive.ubuntu.com`, unpacked them with `dpkg-deb -x`, and copied only the `.so` files into **`/home/interns/Documents/addverb-libs`** (68 files, 43 MB). Packages: libkdl-parser1d, libtinyxml2.6.2v5, libtinyxml2-9, liburdfdom-model3.0, liburdf1d, librosconsole3d, libboost-{filesystem,regex,chrono,thread,program-options}1.74.0, libclass-loader1d, libconsole-bridge1.0, liblog4cxx12, librosconsole-bridge0d, libroscpp4d, libroslib0d, librostime1d, libpocofoundation80, libapr1, libaprutil1, libcpp-common0d, libicu70, libroscpp-serialization0d, librospack0d, libxmlrpcpp3d, libb64-0d, libpcre3. Point the loader at the folder whenever the Addverb code runs:
  ```bash
  cd /home/interns/AddverbJEN6
  LD_LIBRARY_PATH=/home/interns/Documents/addverb-libs pixi run check-binding
  ```
- **Check:** prints `binding ok`, also with `LD_BIND_NOW=1` (every symbol resolves at load time). Not yet tried with the arms connected.

---

## Working recipe (verified 2026-12-18: `put_plastic_bottles_in_bin` seed 0, success 6/6 bottles, twice)
```bash
cd Ora
export UV_CACHE_DIR=$PWD/.cache/uv TMPDIR=/tmp OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       ABC_MJB_CACHE=$PWD/.cache/abc-scenes ABC_MJB_MAX_GB=3 ABC_PREFETCH=0

# once
pixi global install ffmpeg
scripts/playground_setup.sh --trt --precision bf16 --skip-drafter        # see 4 if the TRT download crawls

# 1. model server (own tmux; ready at "STARTUP_WARMUP turns="; curl 127.0.0.1:18371/health -> ok)
tmux new -d -s ora-trt "cd $PWD && TRT_LLM_DISABLE_LOAD_WEIGHTS_IN_PARALLEL=1 scripts/export/serve_trt.sh \
  --gpu 0 --preset abc-sim --precision bf16 --drafter none --context 65536 2>&1 | tee -a logs/ora-trt.log"

# 2. one headless sim station + web, using that server
scripts/playground.sh --prefix abc --model ws://127.0.0.1:18371 --stations 1 --station-gpus 0 --max-clients 1 \
  --no-view --no-prewarm --station-port 8800 --port 8780

# 3. a trial (add --record DIR for a full MCAP)
PYTHONPATH="$PWD:$PWD/ora/external/abc-rigor" envs/abc-sim/.venv/bin/python -m ora.playground.suite \
  outputs/abc/bf16-trt --model 18371 --stations 8800 --tasks '^put_plastic_bottles_in_bin$' --seeds 0

# stop
scripts/playground.sh --stop --prefix abc; tmux kill-session -t ora-trt
```
Measured: about 250 ms per action turn (p50 247 ms), about 1.6 s per reasoning turn, about 4 min per 768-chunk trial (lockstep), and the GPU at 100% load (about 386 W, 75 °C, loud fan but normal). Recording adds no GPU load: it reuses the model's frames, and H.264 encoding runs on the CPU at nice 10.

## Recording and analysing an episode
```bash
# --record on the suite writes <task>/seed-XXX.mcap (+ .mjb scene, .simstate.npz); open the .mcap in Foxglove
E=outputs/recordings/<task>/seed-000_export
envs/abc-sim/.venv/bin/python ora/playground/tools/recording_export.py outputs/recordings/<task>/seed-000.mcap $E
envs/abc-sim/.venv/bin/python scripts/analysis/recording_timeline.py $E --draw-boxes
envs/abc-sim/.venv/bin/python scripts/analysis/reasoning_overlay.py $E          # --speed 2 for 2x playback
```
- `reasoning_overlay.mp4`: the 3 cameras plus a chat panel of the reasoning (the current turn highlighted), a THINK/ACT tag, context kept, task progress, and the groundings drawn on the cameras, at robot time.
- `timeline.csv`: one row per turn (frame, video/sim/wall time, think-or-act, context kept and change, processed, evicted, action temperature, turn time, progress, text). `reasoning.md`: every reasoning turn with its context before → after. `boxes/`: each reasoning turn's groundings on all 3 cameras. `*_realtime.mp4` + `.srt`: per-camera video with the reasoning as subtitles.
- Alignment: video frame *i* = capture *i*+1, and turns map to captures through `observation_seq`. One frame per chunk = 5 control steps (1/6 s of sim time). Groundings are `bbox_2d` / `point_2d` in 0–1000 normalized coordinates of the named camera (`base_0_rgb` = head).
- Finding from the bottle run: all 6 bottles were in the bin by **31 s of sim time**, and the model said so ("All six bottles are in the bin…"), but it never sent "task complete". The trial therefore ran to the 128 s budget.
- Saved example (committed): `experiments/bf16-4090/put_plastic_bottles_in_bin_s0/`, with the overlay video, reasoning, timeline, groundings, result and the raw `.mcap` (force-added; `*.mcap` stays gitignored, so ask before committing more).
