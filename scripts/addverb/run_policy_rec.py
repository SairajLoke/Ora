"""Optional: Addverb's `pixi run policy`, unchanged, plus a 30 fps recording of the head camera (camera_top).

    cd ~/AddverbJEN6
    LD_LIBRARY_PATH=/home/interns/Documents/addverb-libs pixi run python \
        ~/Documents/ora-omni/Ora/scripts/addverb/run_policy_rec.py <the same flags as `pixi run policy`>
    -> Ora/outputs/reasonings/<prompt>_<mmDD_HHMM>.mp4 (+ .times: one wall-clock time per frame)

    pixi run python ~/Documents/ora-omni/Ora/scripts/addverb/run_policy_rec.py --make-video [<that .mp4>]
    -> <that>_overlay.mp4 (no file given: the newest recording): the head camera + Ora's latest reasoning (from the adapter's <prompt>_*.txt, matched by time)

AddverbJEN6 is only imported: CameraCaptureThread is wrapped so this process can read camera_top's latest frame.
run_policy ends with os._exit(), so the video is closed when run_policy stops the cameras (before homing).
"""
import re
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

OUT = Path(__file__).resolve().parents[2] / "outputs/reasonings"
FPS, CAMERA = 30, "camera_top"


def prompt_name(prompt):                     # same file name rule as ora_server.py
    return re.sub(r"_+", "_", re.sub(r"[^A-Za-z0-9_-]", "", re.sub(r"\s+", "_", prompt.strip())))[:120] or "no_prompt"


def record():
    from AddverbJEN6 import camera_thread
    from AddverbJEN6.inference import run_policy

    argv = sys.argv[1:]
    prompt = argv[argv.index("--prompt") + 1] if "--prompt" in argv else ""
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{prompt_name(prompt)}_{time.strftime('%m%d_%H%M')}.mp4"
    stop = threading.Event()

    def loop(cam):
        writer, times = None, []
        next_t = time.monotonic()
        while not stop.is_set():
            with cam.frame_lock:
                frame = None if cam.latest_frame is None else cam.latest_frame.copy()
            if frame is not None:
                if writer is None:
                    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, frame.shape[1::-1])
                    print(f"recording {CAMERA}: {path}", flush=True)
                writer.write(frame)
                times.append(time.time())
            next_t += 1.0 / FPS
            time.sleep(max(0.0, next_t - time.monotonic()))
        if writer is not None:
            writer.release()
            np.savetxt(path.with_suffix(".times"), times, fmt="%.3f")

    cls = camera_thread.CameraCaptureThread
    init, stop_cam = cls.__init__, cls.stop

    def patched_init(self, *a, **k):
        init(self, *a, **k)
        if getattr(self, "camera_name", k.get("camera_name")) == CAMERA:
            self._rec = threading.Thread(target=loop, args=(self,), daemon=True)
            self._rec.start()

    def patched_stop(self, *a, **k):
        if getattr(self, "_rec", None) is not None:
            stop.set()
            self._rec.join(timeout=2.0)
        return stop_cam(self, *a, **k)

    cls.__init__, cls.stop = patched_init, patched_stop
    run_policy.main()                        # click reads the same flags from sys.argv


def make_video(mp4):
    mp4 = Path(mp4)
    times = np.loadtxt(mp4.with_suffix(".times"))
    stem = re.sub(r"_\d{4}_\d{4}$", "", mp4.stem)
    turns = []                               # (wall time, text) from the adapter's reasoning logs of this prompt
    for txt in sorted(OUT.glob(f"{stem}_*.txt")):
        for m in re.finditer(r"\[turn (\d+)[^\]]*wall ([\d.]+)\] (.*?)(?=\n\n\[turn |\Z)", txt.read_text(), re.S):
            if times[0] - 60 <= float(m.group(2)) <= times[-1]:
                turns.append((float(m.group(2)), int(m.group(1)), m.group(3)))
    turns.sort()
    print(f"{len(times)} frames, {len(turns)} reasoning entries")
    cap = cv2.VideoCapture(str(mp4))
    out_path = mp4.with_name(mp4.stem + "_overlay.mp4")
    writer, k = None, 0
    while True:
        ok, frame = cap.read()
        if not ok or k >= len(times):
            break
        h, w = frame.shape[:2]
        panel = np.full((h, 640, 3), 30, np.uint8)
        now = [t for t in turns if t[0] <= times[k]]
        head = f"t = {times[k] - times[0]:5.1f} s"
        lines = [head]
        if now:
            _, n, text = now[-1]
            text = re.sub(r'`?\{"bbox_2d".*?"label": "([^"]*)".*?\}`?', r"[\1]", text)    # boxes -> [label]
            text = text.replace("<think>", "").replace("</think>", "").encode("ascii", "replace").decode()
            lines += [f"Ora, turn {n} (+{times[k] - now[-1][0]:.1f} s ago):", ""]
            for para in text.split("\n"):
                words, line = para.split(), ""
                for word in words:
                    if len(line) + len(word) > 58:
                        lines.append(line)
                        line = ""
                    line += word + " "
                lines.append(line)
        for i, line in enumerate(lines[:h // 20]):
            cv2.putText(panel, line, (10, 24 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 235, 235), 1, cv2.LINE_AA)
        img = np.hstack([frame, panel])
        if writer is None:
            writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, img.shape[1::-1])
        writer.write(img)
        k += 1
    if writer is not None:
        writer.release()
    print(f"video: {out_path}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--make-video"]:            # no file given: the newest recording
        videos = [p for p in OUT.glob("*.mp4") if not p.stem.endswith("_overlay")]
        make_video(sys.argv[2] if len(sys.argv) > 2 else max(videos, key=lambda p: p.stat().st_mtime))
    else:
        record()
