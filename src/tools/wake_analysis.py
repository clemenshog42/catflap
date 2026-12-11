"""Why does the Pi wake up when there is no cat? Replays the recorded clips offline to tune the wake-up rules.

Two parts, both on the clips the Pi server recorded (recordings/*.mp4 + .json):
  detector: face detector (conf 0.1, like the server) on every frame; per clip the max confidence per frame.
            Simulates the idle probe (one detection every --probe-every seconds) for several thresholds and
            "hits needed" and reports false wake-ups on no-cat clips vs found cats on cat clips.
  motion:   MotionDetector with a parameter grid on the same clips; triggers on no-cat clips vs cat clips.
            Approximation: clips only start AFTER a wake-up, so the background is primed on the first frames.

Labels come from the clip .json: a clip is a CAT clip if the flap opened or a cat was decided (events
"Training: ... unlocking" / "Detected ..." / "Clean cat ..." / "prey"), UNSURE if only face_frames > 0, else NO-CAT.
Extra positives: --videos (e.g. videos/legacy/no_prey) are counted as cat clips.

Keeps the Pi cool itself: pauses while the CPU is above --max-temp. Run with the service stopped:

  venv/bin/python src/tools/wake_analysis.py --max-seconds 15 --sample 400
"""
import argparse
import csv
import glob
import json
import os
import random
import sys
import time
from itertools import product

import cv2
import numpy as np

CODE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(CODE_DIR, "src"))
from motion import MotionDetector  # noqa: E402

CAT, UNSURE, NOCAT = "cat", "unsure", "nocat"


def cpu_temp():
    try:
        with open("/sys/class/thermal/thermal_zone0/temp") as f:
            return int(f.read()) / 1000
    except (OSError, ValueError):
        return None


def cool_down(max_temp, resume_temp):
    t = cpu_temp()
    if t is None or t < max_temp:
        return
    print(f"  [thermal] {t:.1f} °C, pausing until {resume_temp:.0f} °C", flush=True)
    while (t := cpu_temp()) is not None and t > resume_temp:
        time.sleep(5)


def label_of(meta):
    text = " ".join(e.get("text", "") for e in meta.get("events", [])).lower()
    if "training" in text or "detected" in text or "clean cat" in text or "prey" in text or meta.get("decisions"):
        return CAT
    if meta.get("face_frames", 0) > 0:
        return UNSURE
    return NOCAT


def load_clips(rec_dir, max_seconds, sample, seed):
    clips = []
    for mp4 in sorted(glob.glob(os.path.join(rec_dir, "*.mp4"))):
        if ".partial" in mp4:
            continue
        try:
            with open(mp4[:-4] + ".json") as f:
                meta = json.load(f)
        except (OSError, ValueError):
            continue
        label = label_of(meta)
        if label == NOCAT and meta.get("duration_s", 0) > max_seconds:
            continue  # only the short no-cat clips: the typical false wake-up
        clips.append(dict(path=mp4, label=label, duration=meta.get("duration_s"), reason=meta.get("reason", ""),
                          frames=meta.get("frames")))
    neg = [c for c in clips if c["label"] == NOCAT]
    if sample and len(neg) > sample:
        keep = set(id(c) for c in random.Random(seed).sample(neg, sample))
        clips = [c for c in clips if c["label"] != NOCAT or id(c) in keep]
    return clips


def read_frames(path, limit=None):
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok or (limit and len(frames) >= limit):
            break
        frames.append(frame)
    cap.release()
    return frames


def clip_fps(clip, n_frames):
    """Real frame rate of a recorded clip (the file says 5 fps, the Pi often reached less)."""
    if clip.get("duration") and n_frames:
        return max(0.5, n_frames / clip["duration"])
    return 5.0


def detector_confs(pipeline, frames):
    out = []
    for frame in frames:
        r = pipeline.run_detector(frame, track=False)
        out.append(float(r.boxes.conf.max()) if r is not None and r.boxes is not None and len(r.boxes) else 0.0)
    return out


def probe_fires(confs, fps, probe_every, threshold, hits):
    """Simulated idle probe: one detection every probe_every s; wake after `hits` probes in a row >= threshold.
    Returns the time (s) of the wake-up or None. Tries every probe phase and reports the earliest, so a clip counts
    as a false wake if ANY timing of the probe would have woken the Pi."""
    step = max(1, int(round(probe_every * fps)))
    best = None
    for phase in range(step):
        streak = 0
        for i in range(phase, len(confs), step):
            streak = streak + 1 if confs[i] >= threshold else 0
            if streak >= hits:
                t = i / fps
                best = t if best is None else min(best, t)
                break
    return best


def motion_fires(frames, min_area, persist, pixel_threshold, prime=3):
    md = MotionDetector(min_area=min_area, persist=persist, pixel_threshold=pixel_threshold)
    for i, frame in enumerate(frames):
        if md.has_motion(frame) and i >= prime:
            return i
    return None


def summarize(rows, key_fields, fire_field):
    """Per parameter combination: share of no-cat clips that fire (false wake) and of cat clips that fire."""
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in key_fields), []).append(r)
    table = []
    for key, rs in sorted(groups.items()):
        neg = [r for r in rs if r["label"] == NOCAT]
        pos = [r for r in rs if r["label"] == CAT]
        unsure = [r for r in rs if r["label"] == UNSURE]
        delays = [r[fire_field] for r in pos if r[fire_field] is not None]
        table.append(dict(zip(key_fields, key),
                          false_wake=f"{sum(r[fire_field] is not None for r in neg)}/{len(neg)}",
                          false_pct=round(100 * sum(r[fire_field] is not None for r in neg) / max(1, len(neg)), 1),
                          cats_found=f"{len(delays)}/{len(pos)}",
                          median_delay_s=round(float(np.median(delays)), 1) if delays else None,
                          unsure_fire=f"{sum(r[fire_field] is not None for r in unsure)}/{len(unsure)}"))
    return table


def print_table(title, table):
    print(f"\n== {title} ==")
    if not table:
        return
    keys = list(table[0].keys())
    print("  ".join(f"{k:>14}" for k in keys))
    for row in table:
        print("  ".join(f"{str(row[k]):>14}" for k in keys))


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recordings", default=os.path.join(CODE_DIR, "recordings"))
    ap.add_argument("--videos", nargs="*", default=[], help="Extra folders with cat videos (counted as cat clips)")
    ap.add_argument("--max-seconds", type=float, default=15.0, help="Only no-cat clips up to this length")
    ap.add_argument("--sample", type=int, default=400, help="Random sample of no-cat clips (0 = all)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--max-frames", type=int, default=150, help="Frames per clip at most")
    ap.add_argument("--probe-every", type=float, default=2.0)
    ap.add_argument("--thresholds", type=float, nargs="*", default=[0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6])
    ap.add_argument("--hits", type=int, nargs="*", default=[1, 2, 3])
    ap.add_argument("--skip-detector", action="store_true")
    ap.add_argument("--skip-motion", action="store_true")
    ap.add_argument("--max-temp", type=float, default=75.0, help="Pause above this CPU temperature (°C)")
    ap.add_argument("--resume-temp", type=float, default=65.0)
    ap.add_argument("--out", default=os.path.join(CODE_DIR, "results", "wake_analysis"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    clips = load_clips(args.recordings, args.max_seconds, args.sample, args.seed)
    for folder in args.videos:
        for mp4 in sorted(glob.glob(os.path.join(folder, "*.mp4"))):
            clips.append(dict(path=mp4, label=CAT, duration=None, reason="test video", frames=None))
    counts = {k: sum(c["label"] == k for c in clips) for k in (CAT, UNSURE, NOCAT)}
    print(f"Clips: {counts}", flush=True)

    pipeline = None
    if not args.skip_detector:
        os.chdir(CODE_DIR)  # model paths are relative to the repository
        from processor import CatFlapProcessor
        pipeline = CatFlapProcessor(use_tracking=False).pipeline

    det_rows, mot_rows, per_clip = [], [], []
    grid = list(product([0.015, 0.03, 0.05, 0.08], [2, 3, 4], [25, 35]))
    start = time.time()
    for n, clip in enumerate(clips, 1):
        cool_down(args.max_temp, args.resume_temp)
        frames = read_frames(clip["path"], args.max_frames)
        if not frames:
            continue
        fps = clip_fps(clip, len(frames)) if clip["duration"] else 8.0
        name = os.path.basename(clip["path"])
        info = dict(clip=name, label=clip["label"], reason=clip["reason"][:30], seconds=round(len(frames) / fps, 1))
        if pipeline is not None:
            confs = detector_confs(pipeline, frames)
            info.update(max_conf=round(max(confs), 3), p90_conf=round(float(np.percentile(confs, 90)), 3),
                        frames_ge_025=sum(c >= 0.25 for c in confs))
            best = int(np.argmax(confs))
            if clip["label"] != CAT and confs[best] >= 0.3:
                cv2.imwrite(os.path.join(args.out, f"falsewake_{confs[best]:.2f}_{name[:-4]}.jpg"), frames[best])
            for thr, hits in product(args.thresholds, args.hits):
                det_rows.append(dict(clip=name, label=clip["label"], threshold=thr, hits=hits,
                                     fire_s=probe_fires(confs, fps, args.probe_every, thr, hits)))
        if not args.skip_motion:
            for min_area, persist, px in grid:
                i = motion_fires(frames, min_area, persist, px)
                mot_rows.append(dict(clip=name, label=clip["label"], min_area=min_area, persist=persist,
                                     pixel_threshold=px, fire_s=None if i is None else round(i / fps, 1)))
        per_clip.append(info)
        if n % 25 == 0 or n == len(clips):
            t = cpu_temp()
            print(f"  {n}/{len(clips)} clips, {time.time() - start:.0f} s"
                  + (f", {t:.1f} °C" if t else ""), flush=True)

    write_csv(os.path.join(args.out, "per_clip.csv"), per_clip)
    if det_rows:
        table = summarize(det_rows, ["threshold", "hits"], "fire_s")
        write_csv(os.path.join(args.out, "probe_rules.csv"), table)
        print_table(f"Idle probe every {args.probe_every:.0f} s (now: threshold 0.1, hits 1)", table)
        for label in (NOCAT, UNSURE, CAT):
            confs = [c["max_conf"] for c in per_clip if c["label"] == label]
            if confs:
                q = np.percentile(confs, [50, 90, 99, 100]).round(3).tolist()
                print(f"  max face conf per clip, {label:>6}: p50/p90/p99/max = {q}")
    if mot_rows:
        table = summarize(mot_rows, ["min_area", "persist", "pixel_threshold"], "fire_s")
        write_csv(os.path.join(args.out, "motion_rules.csv"), table)
        print_table("Motion detector (now: min_area 0.015, persist 2, pixel_threshold 25)", table)
    print(f"\nCSV and example frames in {args.out}")


if __name__ == "__main__":
    main()
