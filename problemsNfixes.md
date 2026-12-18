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

---

## Known pitfalls, handled up front (from reading the code before running)

### 6. "BF16/FP8 need Hopper or Blackwell" (docs) vs our Ada 4090
- Only `--precision mixed` (NVFP4) is hard-blocked to Blackwell (`scripts/playground.sh:215`, `serve_trt.sh`).
- **TRT on sm_89 runs BF16 only:** `--decoder-weights fp8` is refused below SM90 (`scripts/serve_qwen35_trt_streaming.py:280`). Hopper-only kernels (PDL, single-row GEMM) switch off by themselves, and `pdl.py` sizes tiles to the 99 KB shared memory per block.
- FP8 on a 4090 is only possible through **SGLang** (`--quantization fp8`). There, set `OMNI_ATTENTION_BACKEND=triton`, because the default FA3 attention is SM90-only. SGLang also needs an `nvcc`.

### 7. BF16 barely fits in 24 GB
- The weights are 18.9 GB. The authors' 4090 measurement: parallel weight loading ran out of memory, and with `TRT_LLM_DISABLE_LOAD_WEIGHTS_IN_PARALLEL=1` loading peaked at 19.86 GiB and settled at 17.87 GiB. Camera observations and CUDA graphs need more on top.
- **`playground.sh` does not pass that variable to the TRT server.** The tmux command builds its env explicitly (`scripts/playground.sh:270`). → Start the server ourselves with `serve_trt.sh`, which `exec`s in our shell, then point the station at it:
  ```bash
  TRT_LLM_DISABLE_LOAD_WEIGHTS_IN_PARALLEL=1 scripts/export/serve_trt.sh --gpu 0 --preset abc-sim --precision bf16 --drafter none --context 16384
  ```
- Run without the drafter (`--drafter none`) and with a smaller context. A TRT engine fixes the camera shapes at launch, so the preset must match the station (`abc-sim` = 3×450×600).

### 8. Context length vs task length
- Action turns evict their attention history, and only reasoning text builds up, so 16k context is workable for short tasks.
- In `ora/playground/suites/abc_crank.json`, 25 tasks get 768 chunks (about 2 min). Four long ones get 2304 chunks (about 6.4 min) and can exceed even 65k: `sort_nuts_and_bolts`, `sort_lego_blocks`, `multi_drawer_search`, `set_up_chess_pieces_on_board`. Expect `token_limit` on these at small contexts.

### 9. The scene cache would use about half the RAM
- Compiled MuJoCo scenes (about 105 MB each) are cached so task switches are fast. The default location is `/dev/shm/abc-mjb`, which is RAM-backed, with a 450 GB cap clamped to 90% of the filesystem (about 27 GB here). Prewarm is on by default and compiles about 500 GB of scenes for 8×H200 nodes.
- **Fix:** keep the cache on disk and skip prewarm:
  ```bash
  export ABC_MJB_CACHE=$PWD/.cache/abc-scenes ABC_MJB_MAX_GB=60
  scripts/playground.sh ... --no-prewarm
  ```

---

## Reference: environment for every session
```bash
cd Ora
export UV_CACHE_DIR=$PWD/.cache/uv TMPDIR=/tmp OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       ABC_MJB_CACHE=$PWD/.cache/abc-scenes ABC_MJB_MAX_GB=60
```
