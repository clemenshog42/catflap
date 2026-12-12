"""Finds the prey threshold at which every cat in the recorded Pi clips is let in (Pi only).

Criterion for now: all cats in the clips collected on the Pi so far must be allowed inside. This replays the
clips (recordings/*.mp4, frames without overlays) through the same pipeline the Pi server runs (face detector +
prey model on the face crop, ByteTrack, state machine with --history) and records the moving average of the prey
confidence after every update, i.e. exactly the value the state machine compares with the threshold. A clip
would lock the flap if that average reaches the threshold at any point, so the threshold that lets every clip
pass is just above the highest average of all clips.

  python src/tools/calibrate_prey_threshold.py --clips recordings --prey-model models/prey_cls.tflite \
      --prey-pad 0.1 -0.05 0.2 --history 5

Clips whose .json says no cat was seen ("nocat") are skipped (use --all to include them).
"""
import argparse
import csv
import glob
import json
import os
import sys

import cv2
import numpy as np

CODE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(CODE_DIR, "src"))
os.chdir(CODE_DIR)  # model paths are relative to the code folder, like on the Pi


def clip_label(mp4):
    """Decision stored by the recorder next to the clip (prey / clean / face / nocat), None without .json."""
    try:
        with open(mp4[:-4] + ".json") as f:
            meta = json.load(f)
        return meta.get("decision")
    except (OSError, ValueError):
        return None


def replay(mp4, args):
    """Runs one clip through a fresh Pi pipeline. Returns per-clip statistics."""
    import io
    import contextlib
    from processor import CatFlapProcessor

    with contextlib.redirect_stdout(io.StringIO()):  # the processor prints a line per frame
        proc = CatFlapProcessor(use_tracking=not args.no_tracking, history_length=args.history, threshold=args.threshold,
                                classifier_path=args.prey_model, color_mode_classifier=args.prey_color,
                                apply_clahe_classifier=args.prey_clahe, crop_pad=args.prey_pad,
                                detector_path=args.face_model)
    sm = proc.state_machine
    cap = cv2.VideoCapture(mp4)
    frame_idx, face_frames, updates = 0, 0, 0
    max_mean, max_single, max_at = 0.0, 0.0, None
    raw_idx = -1
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        raw_idx += 1
        if raw_idx % args.step:
            continue
        frame_idx += 1
        with contextlib.redirect_stdout(io.StringIO()):
            proc.process_frame(frame, frame_idx)
        if proc.last_num_detections:
            face_frames += 1
        for track in sm.tracks.values():
            if track.last_seen == frame_idx and track.confidence_history:
                updates += 1
                mean = float(np.mean(track.confidence_history))
                if mean > max_mean:
                    max_mean, max_at = mean, raw_idx
                max_single = max(max_single, float(track.confidence_history[-1]))
    cap.release()
    return {"clip": os.path.basename(mp4), "label": clip_label(mp4), "frames": raw_idx + 1,
            "face_frames": face_frames, "updates": updates, "max_mean": max_mean, "max_single": max_single,
            "max_at_frame": max_at}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--clips", default="recordings", help="Folder with the recorded Pi clips (*.mp4 + .json)")
    p.add_argument("--prey-model", default="models/prey_cls.tflite")
    p.add_argument("--prey-color", choices=["grayscale", "rgb"], default="grayscale")
    p.add_argument("--prey-clahe", action="store_true")
    p.add_argument("--face-model", default="models/cat_face_gray320.tflite", help="Same defaults as pi_server.py")
    p.add_argument("--prey-pad", type=float, nargs=3, metavar=("SIDES", "TOP", "BOTTOM"), default=[0.0, -0.2, 0.6])
    p.add_argument("--history", type=int, default=5, help="State machine history length (Pi server default)")
    p.add_argument("--threshold", type=float, default=0.3, help="Current threshold, only for the 'would lock' column")
    p.add_argument("--margin", type=float, default=0.05, help="Added to the highest average for the proposal")
    p.add_argument("--step", type=int, default=1, help="Use every N-th clip frame (the Pi processes ~8 FPS)")
    p.add_argument("--no-tracking", action="store_true")
    p.add_argument("--all", action="store_true", help="Also replay clips labelled 'nocat'")
    p.add_argument("--csv", default="results/prey_threshold_calibration.csv")
    args = p.parse_args()

    clips = sorted(glob.glob(os.path.join(args.clips, "**", "*.mp4"), recursive=True))
    clips = [c for c in clips if ".partial" not in c and (args.all or clip_label(c) != "nocat")]
    if not clips:
        sys.exit(f"No clips found in {args.clips}")
    print(f"{len(clips)} clips, model {args.prey_model}, history {args.history}, pad {args.prey_pad or 'CROP_PAD'}\n")

    rows = []
    print(f"{'clip':45} {'label':6} {'faces':>6} {'upd':>5} {'max mean':>9} {'max 1 frame':>11} {'lock@thr':>8}")
    for c in clips:
        r = replay(c, args)
        r["locks_at_threshold"] = r["max_mean"] >= args.threshold
        rows.append(r)
        print(f"{r['clip'][:45]:45} {str(r['label'])[:6]:6} {r['face_frames']:6d} {r['updates']:5d} "
              f"{r['max_mean']:9.3f} {r['max_single']:11.3f} {'LOCK' if r['locks_at_threshold'] else '-':>8}")

    os.makedirs(os.path.dirname(args.csv), exist_ok=True)
    with open(args.csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    with_cat = [r for r in rows if r["updates"]]
    highest = max((r["max_mean"] for r in with_cat), default=0.0)
    proposal = min(0.99, round(highest + args.margin, 2))
    print(f"\nClips with a tracked cat: {len(with_cat)}/{len(rows)}; at threshold {args.threshold}: "
          f"{sum(r['locks_at_threshold'] for r in rows)} would lock")
    print(f"Highest prey average: {highest:.3f} -> proposed --prey-threshold {proposal} (all clips pass)")
    if proposal >= 0.99:
        print("Warning: some clip reaches ~1.0; no threshold below 1 lets it pass. Check that clip (real prey?).")
    print(f"Per-clip table: {args.csv}")


if __name__ == "__main__":
    main()
