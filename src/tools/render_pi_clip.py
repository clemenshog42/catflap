"""Renders a clip recorded by the Pi server (recordings/*.mp4 + .json) with the detections drawn in, in the
style of the presentation videos from render_overlay.py --clean, e.g. for the slide "Die Klappe an der echten Tür".

Input: the clip and the raw per-frame CSV of run_inference.py for it, e.g. (with or without --no-tracking)
  venv/bin/python src/evaluation/run_inference.py --config two_stage --no-tracking --videos /tmp/piclip --fps 5 \
      --detector models/cat_face_gray.tflite --segmenter models/prey_gray.tflite --out /tmp/piclip_raw

Drawn in, as in render_overlay.py: face box coloured by the state of the replayed state machine (Pi settings,
--history/--threshold), with face and prey confidence and the running average; the segmentation crop (cyan:
complete, magenta: leaves the image, does not count) and an inset with what the segmentation model gets.
Different from render_overlay.py:
  - the flap label shows what the REAL flap did, taken from the clip's event log (.json): training-mode and
    clean-cat openings, prey locks, auto-lock;
  - plays in real time: the Pi wrote the clips with 5 fps in the header but recorded fewer frames per second,
    so the frame rate is taken from frames / duration_s of the .json;
  - frames are upscaled (--scale, default 2) before drawing, so the labels stay sharp on a slide;
  - top right: the clock time of the recording;
  - weak detections below --min-conf are not drawn; a box stays --hold frames, so it can be seen at ~4 fps.
Writes mp4v (the Pi has no ffmpeg binary); encode to H.264 elsewhere, e.g.
  ffmpeg -i out.mp4 -c:v libx264 -pix_fmt yuv420p -crf 23 -movflags +faststart out_h264.mp4

Usage: venv/bin/python src/tools/render_pi_clip.py CLIP.mp4 RAW.csv OUT.mp4
"""
import argparse
import csv
import json
import os
import sys
from datetime import datetime, timedelta

import cv2
import numpy as np

CODE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(CODE_DIR, "src"))
from state_machine import StateMachine, State  # noqa: E402
from crop import crop_region  # noqa: E402

# Same colours and words as render_overlay.py (pandas-free copy, the Pi has no pandas)
COL = {State.GATHERING_HISTORY: (0, 170, 255), State.CAT_NO_PREY: (60, 200, 60), State.CAT_WITH_PREY: (50, 50, 230)}
NAME = {State.GATHERING_HISTORY: "prueft", State.CAT_NO_PREY: "sauber", State.CAT_WITH_PREY: "Beute"}
FONT = cv2.FONT_HERSHEY_SIMPLEX
CYAN, MAGENTA = (230, 210, 0), (200, 0, 220)
GREEN, RED, GREY = (60, 160, 60), (50, 50, 200), (40, 40, 40)


def text(img, s, org, scale=0.6, col=(255, 255, 255), bg=None, th=2):
    (tw, tht), _ = cv2.getTextSize(s, FONT, scale, th)
    x, y = org
    if bg is not None:
        cv2.rectangle(img, (x - 6, y - tht - 8), (x + tw + 6, y + 8), bg, -1)
    cv2.putText(img, s, (x, y), FONT, scale, col, th, cv2.LINE_AA)
    return tw


def segmentation_input(frame, region, size):
    """The crop as the segmentation model sees it: padded to a square with black borders, greyscale."""
    x1, y1, x2, y2 = region
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return np.zeros((size, size, 3), np.uint8)
    ch, cw = crop.shape[:2]
    m = max(ch, cw)
    t, l = (m - ch) // 2, (m - cw) // 2
    sq = cv2.copyMakeBorder(crop, t, m - ch - t, l, m - cw - l, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    g = cv2.cvtColor(cv2.cvtColor(sq, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    return cv2.resize(g, (size, size))


def load_detections(csv_path, min_conf):
    """frame -> list of detections (track id, box, face conf, prey conf); weak boxes left out."""
    out = {}
    with open(csv_path) as f:
        for r in csv.DictReader(f):
            if not r["track_id"] or not r["det_conf"] or float(r["det_conf"]) < min_conf:
                continue
            out.setdefault(int(r["frame"]), []).append(dict(
                tid=int(float(r["track_id"])), box=tuple(float(r[k]) for k in ("x1", "y1", "x2", "y2")),
                det=float(r["det_conf"]), prey=float(r["prey_conf"])))
    return out


def replay(dets_by_frame, n_frames, history, threshold, w, h):
    """State machine with the Pi's settings over the logged detections; per frame what to draw."""
    sm = StateMachine(history, threshold, 30)
    names = {}  # tracker id -> 1, 2, ... in order of appearance
    out = {}
    for i in range(n_frames):
        drawn = []
        for d in dets_by_frame.get(i, []):
            region, inside = crop_region(d["box"], w, h)
            st = sm.update(d["tid"], d["prey"], i, inside)
            hist = sm.tracks[d["tid"]].confidence_history
            names.setdefault(d["tid"], len(names) + 1)
            drawn.append(dict(d, region=region, inside=inside, state=st, n=len(hist), name=names[d["tid"]],
                              avg=float(np.mean(hist)) if len(hist) else 0.0))
        sm.process_global_state(i, current_time=float(i))
        if drawn:
            out[i] = drawn
    return out


def flap_timeline(meta):
    """(time s, open?, text) changes of the real flap from the clip's event log."""
    changes = []
    for e in meta.get("events", []):
        t, s = e.get("t", 0.0), e.get("text", "").lower()
        if "training" in s and "unlocking" in s:
            changes.append((t, True, "Training: Gesicht erkannt"))
        elif "clean cat detected, unlocking" in s or "unlocked manually" in s:
            changes.append((t, True, "saubere Katze"))
        elif "prey detected, locking" in s or "auto-lock" in s or "locked manually" in s:
            changes.append((t, False, ""))
    return changes


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clip")
    ap.add_argument("raw_csv")
    ap.add_argument("out")
    ap.add_argument("--history", type=int, default=10, help="state machine history (Pi server default)")
    ap.add_argument("--threshold", type=float, default=0.3)
    ap.add_argument("--min-conf", type=float, default=0.25, help="face boxes below this are not drawn")
    ap.add_argument("--hold", type=int, default=2, help="a box stays visible for this many frames")
    ap.add_argument("--scale", type=float, default=2.0)
    ap.add_argument("--start-locked", action="store_true", default=True,
                    help="flap state before the first event (the Pi locks in automatic/training mode)")
    a = ap.parse_args()

    with open(a.clip[:-4] + ".json") as f:
        meta = json.load(f)
    cap = cv2.VideoCapture(a.clip)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = n / meta["duration_s"] if meta.get("duration_s") else cap.get(cv2.CAP_PROP_FPS)
    start = datetime.strptime(meta["start"], "%Y-%m-%d %H:%M:%S")
    S = a.scale
    W, H = int(w * S), int(h * S)

    draw = replay(load_detections(a.raw_csv, a.min_conf), n, a.history, a.threshold, w, h)
    flap = flap_timeline(meta)
    vw = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    inset = int(H * 0.36)
    last, last_i = [], -10
    for i in range(n):
        ok, f = cap.read()
        if not ok:
            break
        f = cv2.resize(f, (W, H), interpolation=cv2.INTER_CUBIC)
        clean = f.copy()
        t = i / fps
        if i in draw:
            last, last_i = draw[i], i
        dets = last if i - last_i < a.hold else []
        for k, d in enumerate(dets):
            rx1, ry1, rx2, ry2 = (int(v * S) for v in d["region"])
            rc = CYAN if d["inside"] else MAGENTA
            cv2.rectangle(f, (rx1, ry1), (rx2 - 1, ry2 - 1), rc, 3)
            c = COL.get(d["state"], (200, 200, 200))
            x1, y1, x2, y2 = (int(v * S) for v in d["box"])
            cv2.rectangle(f, (x1, y1), (x2, y2), c, 4)
            # Labels above the box; a face at the top edge gets them inside the box, below the flap banner
            ty = y1 if y1 >= 190 else max(y1, 0) + 190
            lx = min(max(x1 + 6, 46), W - 640)
            text(f, f"Katze {d['name']}: {NAME.get(d['state'], '')}  (Gesicht {d['det']:.2f})", (lx, ty - 52), 0.9, bg=c)
            text(f, f"Beute {d['prey']:.2f}  Schnitt {d['avg']:.2f} ({d['n']}/{a.history})", (lx, ty - 12), 0.9, bg=c)
            img = segmentation_input(clean, (rx1, ry1, rx2, ry2), inset)
            cv2.rectangle(img, (0, 0), (inset - 1, inset - 1), rc, 5)
            ox, oy = W - (k + 1) * (inset + 16), H - inset - 16
            f[oy:oy + inset, ox:ox + inset] = img
            text(f, f"Segmentierung, Katze {d['name']}", (ox + 10, oy + 34), 0.75, bg=GREY)
            if not d["inside"]:
                text(f, "ueber dem Bildrand: zaehlt nicht", (ox + 10, oy + inset - 18), 0.7, bg=MAGENTA)
        is_open, why = not a.start_locked, ""
        for ct, op, reason in flap:
            if ct <= t:
                is_open, why = op, reason
        label = f"Klappe: {'OFFEN' if is_open else 'GESPERRT'}" + (f" ({why})" if is_open and why else "")
        text(f, label, (40, 70), 1.3, bg=GREEN if is_open else RED, th=3)
        clock = (start + timedelta(seconds=t)).strftime("%H:%M:%S")
        text(f, clock, (W - 200, 66), 1.2, bg=GREY, th=3)
        vw.write(f)
    vw.release()
    print(f"{a.out}: {n} frames, {fps:.2f} fps, {n / fps:.1f} s, {W}x{H}")


if __name__ == "__main__":
    main()
