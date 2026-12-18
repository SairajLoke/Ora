"""Per-turn timeline of an Ora episode recording, aligned to its exported camera videos.

  envs/abc-sim/.venv/bin/python scripts/analysis/recording_timeline.py EXPORT_DIR [--draw-boxes]

EXPORT_DIR is the output of ora/playground/tools/recording_export.py (events.jsonl, head.mp4, ...). Writes into it:
- timeline.csv:   one row per model turn: frame / video / sim time, think-or-act route, tokens kept vs evicted,
                  action temperature, turn time, task progress, reasoning text (if a think turn)
- reasoning.md:   every reasoning turn in full, with its time, frame, context before/after and grounded boxes
- <camera>.srt:   subtitles carrying each reasoning text, for the 5x-fast videos (one frame per chunk at 30 fps)
- <camera>_realtime.mp4 + .srt: the same frames at 6 fps (one chunk = 5 control steps at 30 Hz), i.e. robot time
- boxes/turn_XXX.png (--draw-boxes): the head frame of each reasoning turn with its bbox_2d groundings drawn

Alignment: video frame i is capture_seq i + 1; a turn's observation_seq maps to its capture_seq through
/policy/observation. Sim time of capture k is (k - 1) * 5 / 30 s (lockstep: physics waits for the model).
Tokens: server.resident_tokens = attention context kept after the turn; server.physical_tokens = everything the
session has processed. evicted_total = physical - resident (action-turn observations dropped after decoding).
"""
import argparse
import csv
import json
import re
from pathlib import Path

CHUNK_S = 5 / 30  # one action chunk = 5 control steps at 30 Hz
FAST_FPS, REAL_FPS = 30.0, 1 / CHUNK_S
GROUND = re.compile(r'\{[^{}]*"(?:bbox_2d|point_2d)"[^{}]*\}')  # {"bbox_2d"|"point_2d": [...], "label", "camera"}
CAMS = {"base_0_rgb": "head", "left_wrist_0_rgb": "left_wrist", "right_wrist_0_rgb": "right_wrist"}


def groundings(text):
    out = []
    for m in GROUND.finditer(text):
        try:
            g = json.loads(m.group(0))
        except json.JSONDecodeError:
            continue
        kind = "bbox_2d" if "bbox_2d" in g else "point_2d"
        out.append({"kind": kind, "xy": g[kind], "label": g.get("label", ""), "camera": CAMS.get(g.get("camera"), "head")})
    return out


def srt_time(s):
    ms = int(round(s * 1000))
    return f"{ms // 3600000:02}:{ms // 60000 % 60:02}:{ms // 1000 % 60:02},{ms % 1000:03}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("export_dir")
    p.add_argument("--draw-boxes", action="store_true")
    a = p.parse_args()
    out = Path(a.export_dir)

    obs_capture, captures, routes, debug, reasoning, replay = {}, {}, {}, {}, {}, {}
    start = None
    for line in open(out / "events.jsonl"):
        e = json.loads(line)
        topic, ev, t = e["topic"], e.get("event"), e["log_time_ns"]
        start = t if start is None else start
        if topic == "/policy/observation":
            obs_capture[e["observation_seq"]] = e["capture_seq"]
            replay[e["observation_seq"]] = e.get("replay", False)
        elif topic == "/observation":
            captures[e["capture_seq"]] = e.get("metrics", {})
        elif topic == "/episode" and ev == "route":
            d = e["data"]
            routes[d["turn_id"]] = (d["observation_seq"], d["route"], t)
        elif topic == "/episode" and ev == "debug":
            debug[e["data"]["turn_id"]] = e["data"]["fields"]
        elif topic == "/policy/reasoning":
            reasoning[e["turn_id"]] = e["text"].strip()

    rows, last_resident = [], 0
    for turn in sorted(routes):
        oseq, route, t = routes[turn]
        cap = obs_capture.get(oseq)
        f = debug.get(turn, {})
        resident, physical = f.get("server.resident_tokens"), f.get("server.physical_tokens")
        m = captures.get(cap, {})
        rows.append({
            "turn_id": turn, "observation_seq": oseq, "capture_seq": cap,
            "video_frame": cap - 1 if cap else None,
            "video_time_s": round((cap - 1) / FAST_FPS, 3) if cap else None,
            "sim_time_s": round((cap - 1) * CHUNK_S, 3) if cap else None,
            "wall_time_s": round((t - start) / 1e9, 3),
            "route": "think" if route == "text" else "act",
            "repeated_frame": replay.get(oseq, False),
            "context_kept_tokens": resident,
            "context_change": None if resident is None else resident - last_resident,
            "processed_total_tokens": physical,
            "evicted_total_tokens": None if resident is None or physical is None else physical - resident,
            "action_temperature": f.get("anti_stall.action_temperature"),
            "turn_ms": round(f["server.turn_ms"], 1) if "server.turn_ms" in f else None,
            "bottles_in_bin": m.get("num_bottles_in_bin"),
            "reward": m.get("reward"),
            "success": m.get("success"),
            "reasoning": reasoning.get(turn, ""),
        })
        if resident is not None:
            last_resident = resident

    with open(out / "timeline.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    think = [r for r in rows if r["reasoning"]]
    # the context a think turn adds shows up in the next action turn's debug fields
    after = {}
    for i, r in enumerate(rows):
        if r["reasoning"]:
            nxt = next((x for x in rows[i + 1:] if x["context_kept_tokens"] is not None), None)
            prev = next((x for x in reversed(rows[:i]) if x["context_kept_tokens"] is not None), None)
            after[r["turn_id"]] = (prev["context_kept_tokens"] if prev else 0,
                                   nxt["context_kept_tokens"] if nxt else None)
    with open(out / "reasoning.md", "w") as fh:
        fh.write(f"# Reasoning turns ({len(think)})\n\n")
        for r in think:
            before, aft = after[r["turn_id"]]
            boxes = groundings(r["reasoning"])
            fh.write(f"## Turn {r['turn_id']} · sim {r['sim_time_s']:.1f} s · frame {r['video_frame']} "
                     f"(fast video {r['video_time_s']:.2f} s)\n\n")
            fh.write(f"- bottles in bin: {r['bottles_in_bin']} · context kept: {before} → {aft} tokens\n")
            if boxes:
                fh.write("- grounded: " + "; ".join(f"{g['label']} ({g['kind'][:-3]} {g['xy']} on {g['camera']})" for g in boxes) + "\n")
            fh.write("\n```text\n" + r["reasoning"] + "\n```\n\n")

    cams = [c.stem for c in out.glob("*.mp4") if not c.stem.endswith("_realtime")]
    for fps, suffix in ((FAST_FPS, ""), (REAL_FPS, "_realtime")):
        for cam in cams:
            with open(out / f"{cam}{suffix}.srt", "w") as fh:
                for i, r in enumerate(think, 1):
                    t0 = r["video_frame"] / fps
                    nxt = think[i]["video_frame"] / fps if i < len(think) else t0 + 8
                    text = GROUND.sub(lambda mm: f"[{json.loads(mm.group(0)).get('label', '')}]", r["reasoning"]).replace("</think>", "").strip()
                    fh.write(f"{i}\n{srt_time(t0)} --> {srt_time(min(nxt, t0 + (8 if fps == REAL_FPS else 3)))}\n"
                             f"T{r['turn_id']} · {r['bottles_in_bin']} in bin\n{text}\n\n")

    import av
    for cam in cams:  # same frames at robot time
        src, dst = av.open(str(out / f"{cam}.mp4")), av.open(str(out / f"{cam}_realtime.mp4"), "w")
        sin = src.streams.video[0]
        so = dst.add_stream("libx264", rate=int(REAL_FPS))
        so.width, so.height, so.pix_fmt, so.options = sin.width, sin.height, "yuv420p", {"crf": "18"}
        for i, frame in enumerate(src.decode(sin)):
            frame = av.VideoFrame.from_ndarray(frame.to_ndarray(format="rgb24"), format="rgb24")
            frame.pts = i  # one frame per chunk; the stream's time base is 1/REAL_FPS
            for pkt in so.encode(frame):
                dst.mux(pkt)
        for pkt in so.encode():
            dst.mux(pkt)
        src.close()
        dst.close()

    if a.draw_boxes:  # coordinates are normalized to 0-1000 on the named camera's frame
        from PIL import Image, ImageDraw
        frames = {cam: [f.to_image() for f in av.open(str(out / f"{cam}.mp4")).decode(video=0)] for cam in cams}
        (out / "boxes").mkdir(exist_ok=True)
        for r in think:
            gs = groundings(r["reasoning"])
            if not gs:
                continue
            tiles = []
            for cam in ("head", "left_wrist", "right_wrist"):
                img = frames[cam][r["video_frame"]].copy()
                d = ImageDraw.Draw(img)
                W, H = img.size
                d.text((4, 4), f"{cam}  T{r['turn_id']}  sim {r['sim_time_s']:.1f}s", fill=(255, 255, 255))
                for g in (g for g in gs if g["camera"] == cam):
                    if g["kind"] == "bbox_2d":
                        x0, y0, x1, y1 = [v / 1000 * s for v, s in zip(g["xy"], (W, H, W, H))]
                        d.rectangle([x0, y0, x1, y1], outline=(255, 40, 40), width=3)
                        d.text((x0 + 2, max(0, y0 - 12)), g["label"], fill=(255, 255, 0))
                    else:
                        x, y = g["xy"][0] / 1000 * W, g["xy"][1] / 1000 * H
                        d.ellipse([x - 7, y - 7, x + 7, y + 7], outline=(40, 255, 40), width=3)
                        d.text((x + 9, y - 6), g["label"], fill=(40, 255, 40))
                tiles.append(img)
            sheet = Image.new("RGB", (sum(t.width for t in tiles), max(t.height for t in tiles)))
            x = 0
            for t in tiles:
                sheet.paste(t, (x, 0))
                x += t.width
            sheet.save(out / "boxes" / f"turn_{r['turn_id']:03}.png")

    acts = sum(r["route"] == "act" for r in rows)
    print(json.dumps({"turns": len(rows), "act": acts, "think": len(think), "captures": len(captures),
                      "peak_context": max((r["context_kept_tokens"] or 0) for r in rows),
                      "outputs": ["timeline.csv", "reasoning.md", "*.srt", "*_realtime.mp4"]
                      + (["boxes/"] if a.draw_boxes else [])}))


if __name__ == "__main__":
    main()
