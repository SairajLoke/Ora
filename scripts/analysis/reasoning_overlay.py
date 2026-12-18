"""Render an Ora episode as one video: the three cameras plus a chat panel of the model's reasoning, in sync.

  envs/abc-sim/.venv/bin/python scripts/analysis/reasoning_overlay.py EXPORT_DIR [--speed 1.0] [--out NAME.mp4]

EXPORT_DIR must hold the recording_export.py outputs (head/left_wrist/right_wrist.mp4) and timeline.csv from
scripts/analysis/recording_timeline.py. Left: chat panel; each reasoning turn appears as a message at its frame
(newest at the bottom), the current one highlighted, older ones dimmed; a status bar shows sim time, task progress,
the attention context kept and whether this frame is a think or an act turn. Right: head camera on top, wrists
below; the current reasoning's groundings (bbox_2d boxes, point_2d goals) are drawn on the camera they name.
One video frame per action chunk; --speed 1 plays at robot time (6 fps = 5 control steps at 30 Hz per chunk).
"""
import argparse
import csv
import json
import re
from pathlib import Path

import av
from PIL import Image, ImageDraw, ImageFont

FONT_DIR = Path("/usr/share/fonts/truetype/dejavu")
GROUND = re.compile(r'`?\{[^{}]*"(?:bbox_2d|point_2d)"[^{}]*\}`?')
CAMS = {"base_0_rgb": "head", "left_wrist_0_rgb": "left_wrist", "right_wrist_0_rgb": "right_wrist"}
PANEL_W, PAD, GAP = 560, 14, 10
BG, BUBBLE, BUBBLE_NOW, ACCENT = (24, 26, 32), (44, 47, 56), (34, 58, 92), (90, 170, 255)
TEXT, DIM, GOOD, THINK = (235, 238, 245), (140, 146, 160), (90, 220, 120), (255, 196, 60)


def font(size, bold=False):
    return ImageFont.truetype(str(FONT_DIR / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")), size)


F_TEXT, F_HEAD, F_STATUS, F_LABEL = font(15), font(13, True), font(15, True), font(13, True)


def groundings(text):
    out = []
    for m in GROUND.finditer(text):
        try:
            g = json.loads(m.group(0).strip("`"))
        except json.JSONDecodeError:
            continue
        kind = "bbox_2d" if "bbox_2d" in g else "point_2d"
        out.append({"kind": kind, "xy": g[kind], "label": g.get("label", ""), "camera": CAMS.get(g.get("camera"), "head")})
    return out


def clean(text):
    text = GROUND.sub(lambda m: "«" + json.loads(m.group(0).strip("`")).get("label", "") + "»", text)
    return re.sub(r"\n{2,}", "\n", text.replace("</think>", "").replace("<think>", "")).strip()


def wrap(text, f, width):
    lines = []
    for para in text.split("\n"):
        line = ""
        for word in para.split(" "):
            trial = (line + " " + word).strip()
            if f.getlength(trial) <= width or not line:
                line = trial
            else:
                lines.append(line)
                line = word
        lines.append(line)
    return lines


def bubble(msg, now, width):
    """One chat message as an image: header line plus wrapped text."""
    lines = wrap(msg["text"], F_TEXT, width - 2 * PAD - 6)
    lh = F_TEXT.size + 5
    h = PAD + F_HEAD.size + 8 + lh * len(lines) + PAD
    img = Image.new("RGB", (width, h), BG)
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([0, 0, width - 1, h - 1], radius=10, fill=BUBBLE_NOW if now else BUBBLE,
                        outline=ACCENT if now else None, width=2)
    color = TEXT if now else DIM
    d.text((PAD, PAD), msg["header"], font=F_HEAD, fill=ACCENT if now else DIM)
    y = PAD + F_HEAD.size + 8
    for ln in lines:
        x = PAD
        for i, part in enumerate(re.split(r"(«[^»]*»)", ln)):  # groundings in yellow
            if not part:
                continue
            c = (THINK if now else (170, 150, 90)) if part.startswith("«") else color
            d.text((x, y), part, font=F_TEXT, fill=c)
            x += F_TEXT.getlength(part)
        y += lh
    return img


def main():
    p = argparse.ArgumentParser()
    p.add_argument("export_dir")
    p.add_argument("--speed", type=float, default=1.0)
    p.add_argument("--out", default="reasoning_overlay.mp4")
    a = p.parse_args()
    out = Path(a.export_dir)
    rows = list(csv.DictReader(open(out / "timeline.csv")))

    # per video frame: latest context kept, progress, whether a think turn happened on this frame
    by_frame, msgs, ctx = {}, [], 0
    for r in rows:
        if r["video_frame"] == "":
            continue
        f = int(r["video_frame"])
        st = by_frame.setdefault(f, {"think": False})
        if r["context_kept_tokens"]:
            ctx = int(r["context_kept_tokens"])
        st.update(ctx=ctx, bottles=r["bottles_in_bin"], success=r["success"] == "True")
        if r["reasoning"]:
            st["think"] = True
            msgs.append({"frame": f, "turn": int(r["turn_id"]), "raw": r["reasoning"], "text": clean(r["reasoning"]),
                         "ground": groundings(r["reasoning"]),
                         "header": f"T{r['turn_id']} · {float(r['sim_time_s']):.1f} s · {r['bottles_in_bin']} in bin"})

    vids = {c: av.open(str(out / f"{c}.mp4")) for c in ("head", "left_wrist", "right_wrist")}
    decoders = {c: v.decode(video=0) for c, v in vids.items()}
    W0, H0 = vids["head"].streams.video[0].width, vids["head"].streams.video[0].height
    cam_w, cam_h = W0, H0 + H0 // 2
    W, H = PANEL_W + cam_w, cam_h + (cam_h % 2)
    fps = round(6 * a.speed)
    dst = av.open(str(out / a.out), "w")
    so = dst.add_stream("libx264", rate=fps)
    so.width, so.height, so.pix_fmt, so.options = W, H, "yuv420p", {"crf": "20"}

    cache, f, st = {}, 0, {"ctx": 0, "bottles": "0", "success": False, "think": False}
    total = vids["head"].streams.video[0].frames
    while True:
        try:
            frames = {c: next(d).to_image() for c, d in decoders.items()}
        except StopIteration:
            break
        st = {**st, **by_frame.get(f, {"think": False})}
        shown = [m for m in msgs if m["frame"] <= f]
        cur = shown[-1] if shown else None

        # cameras with the current reasoning's groundings
        for m in (cur["ground"] if cur else []):
            img = frames[m["camera"]]
            d = ImageDraw.Draw(img)
            w, h = img.size
            if m["kind"] == "bbox_2d":
                x0, y0, x1, y1 = [v / 1000 * s for v, s in zip(m["xy"], (w, h, w, h))]
                d.rectangle([x0, y0, x1, y1], outline=(255, 70, 70), width=2)
                d.text((x0 + 2, max(0, y0 - 15)), m["label"], font=F_LABEL, fill=(255, 230, 80))
            else:
                x, y = m["xy"][0] / 1000 * w, m["xy"][1] / 1000 * h
                d.ellipse([x - 7, y - 7, x + 7, y + 7], outline=GOOD, width=3)
                d.text((x + 10, y - 8), m["label"], font=F_LABEL, fill=GOOD)
        canvas = Image.new("RGB", (W, H), BG)
        canvas.paste(frames["head"], (PANEL_W, 0))
        half = (W0 // 2, H0 // 2)
        canvas.paste(frames["left_wrist"].resize(half), (PANEL_W, H0))
        canvas.paste(frames["right_wrist"].resize(half), (PANEL_W + W0 // 2, H0))
        d = ImageDraw.Draw(canvas)
        for x, y, name in ((PANEL_W + 6, 4, "head"), (PANEL_W + 6, H0 + 4, "left wrist"), (PANEL_W + W0 // 2 + 6, H0 + 4, "right wrist")):
            d.text((x, y), name, font=F_LABEL, fill=(255, 255, 255))

        # status bar
        bar_h = 74
        d.rectangle([0, 0, PANEL_W, bar_h], fill=(16, 17, 22))
        d.text((PAD, 10), f"sim {f / 6:6.1f} s   frame {f}/{total - 1}", font=F_STATUS, fill=TEXT)
        d.text((PAD, 32), f"bottles in bin {st['bottles']}/6" + ("   ✓ success" if st["success"] else ""), font=F_STATUS,
               fill=GOOD if st["success"] else TEXT)
        d.text((PAD, 52), f"context kept {st['ctx']:,} tok · reasoning turns {len(shown)}", font=F_HEAD, fill=DIM)
        tag, col = ("THINK", THINK) if st["think"] else ("ACT", GOOD)
        tw = F_STATUS.getlength(tag) + 20
        d.rounded_rectangle([PANEL_W - PAD - tw, 12, PANEL_W - PAD, 38], radius=8, fill=col)
        d.text((PANEL_W - PAD - tw + 10, 16), tag, font=F_STATUS, fill=(20, 20, 20))

        # chat: newest at the bottom, stack upward until the panel is full
        y = H - GAP
        for m in reversed(shown):
            key = (m["turn"], m is cur)
            if key not in cache:
                cache[key] = bubble(m, m is cur, PANEL_W - 2 * GAP)
            b = cache[key]
            y -= b.height
            if y < bar_h + GAP:
                break
            canvas.paste(b, (GAP, y))
            y -= GAP
        if not shown:
            d.text((PAD, bar_h + 20), "waiting for the first reasoning turn…", font=F_TEXT, fill=DIM)

        frame = av.VideoFrame.from_image(canvas)
        for pkt in so.encode(frame):
            dst.mux(pkt)
        f += 1
    for pkt in so.encode():
        dst.mux(pkt)
    dst.close()
    print(json.dumps({"out": str(out / a.out), "frames": f, "fps": fps, "size": [W, H], "messages": len(msgs)}))


if __name__ == "__main__":
    main()
