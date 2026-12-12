"""Per-stage run time of the Pi pipeline on recorded clips (run on the Raspberry Pi).

For every prey model given, a CatFlapProcessor with the face detector processes the clip frames in a loop.
The face detector (incl. ByteTrack) and the prey model are timed separately by wrapping the pipeline methods;
the whole process_frame call gives the frame time. Frames with and without a detected face are reported apart,
because the prey model only runs when there is a face.

    python tools/benchmark_pi.py --clips /dev/shm/bench/*.mp4 --frames 300 \
        --prey-model models/prey_cls.tflite:0.0,-0.2,0.6 --prey-model models/prey_gray.tflite
"""
import argparse
import os
import statistics
import sys
import time

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from processor import CatFlapProcessor  # noqa: E402


def frames(clips, n, flip=False):
    out = []
    while len(out) < n:
        for c in clips:
            cap = cv2.VideoCapture(c)
            ok, f = cap.read()
            while ok and len(out) < n:
                out.append(cv2.flip(f, -1) if flip else f)
                ok, f = cap.read()
            cap.release()
        if not out:
            raise SystemExit("no frames")
    return out


def stats(xs):
    if not xs:
        return "n=0"
    xs = sorted(xs)
    p95 = xs[min(len(xs) - 1, int(0.95 * len(xs)))]
    return f"n={len(xs)} mean={statistics.mean(xs):.1f} ms median={statistics.median(xs):.1f} ms p95={p95:.1f} ms"


def bench(face_model, prey_spec, imgs, warmup=10):
    path, _, pad = prey_spec.partition(":")
    kw = {"crop_pad": [float(v) for v in pad.split(",")]} if pad else {}
    proc = CatFlapProcessor(detector_path=face_model, classifier_path=path, history_length=5, threshold=0.85,
                            color_mode_classifier="grayscale", apply_clahe_classifier=False, **kw)
    pipe = proc.pipeline
    t_det, t_prey = [], []
    det, prey = pipe.run_detector, pipe.run_prey_detector

    def timed_det(*a, **k):
        t = time.perf_counter(); r = det(*a, **k); t_det.append((time.perf_counter() - t) * 1000); return r

    def timed_prey(*a, **k):
        t = time.perf_counter(); r = prey(*a, **k); t_prey.append((time.perf_counter() - t) * 1000); return r

    pipe.run_detector, pipe.run_prey_detector = timed_det, timed_prey
    with_face, without_face = [], []
    for i, img in enumerate(imgs):
        n_prey = len(t_prey)
        t = time.perf_counter()
        proc.process_frame(img.copy(), i + 1)
        dt = (time.perf_counter() - t) * 1000
        if i < warmup:
            continue
        (with_face if len(t_prey) > n_prey else without_face).append(dt)
    t_det, t_prey = t_det[warmup:], t_prey[warmup:]
    total = with_face + without_face
    print(f"\n== face={os.path.basename(face_model)} prey={os.path.basename(path)} {kw}")
    print("face detector + tracker per frame:", stats(t_det))
    print("prey model per face crop:         ", stats(t_prey))
    print("frame without prey model run:     ", stats(without_face))
    print("frame with prey model run:        ", stats(with_face))
    print(f"FPS all frames {1000 / statistics.mean(total):.1f}, frames with a face {1000 / statistics.mean(with_face):.1f}"
          if with_face else f"FPS all frames {1000 / statistics.mean(total):.1f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", nargs="+", required=True)
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--face-model", default="models/cat_face_gray320.tflite")
    ap.add_argument("--prey-model", action="append", required=True, help="path[:sides,top,bottom]")
    ap.add_argument("--flip", action="store_true", help="the clips are stored unflipped")
    a = ap.parse_args()
    imgs = frames(a.clips, a.frames, a.flip)
    print(f"{len(imgs)} frames {imgs[0].shape[1]}x{imgs[0].shape[0]}, threads={os.cpu_count()}")
    for spec in a.prey_model:
        bench(a.face_model, spec, imgs)


if __name__ == "__main__":
    main()
