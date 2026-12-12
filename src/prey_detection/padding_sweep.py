"""Finds the crop padding (and training setup) for the Pi's yolo-cls prey classifier.

The classifier sees the face crop built by crop.make_prey_crop (same code as on the Pi). Which padding around the
face box keeps the prey in view, and which augmentations generalise, is measured here instead of guessed:

  faces   Detect cat faces once with the Pi's detector (greyscale TFLite) on the prey images and on a sample of
          clean Crawford images; keep images with exactly one face; split train/val by image groups (near
          duplicates stay together). -> <work>/faces.json
  vcache  Detect + track faces on the annotated test videos (8 FPS, like the Pi) -> <work>/videos.json
  run     For each config (pad x augmentation x imgsz): build crops, train yolo26n-cls on CPU, evaluate
            - image val: AUC, prey recall at 5 % clean false positives
            - video frames (single-cat veo videos, labelled from the annotations): AUC, recall at 5 % FP
            - video decisions (history 5): threshold that lets every no_prey video pass, then how many
              with_prey videos lock
          and append a row to <work>/sweep.csv; a contact sheet of crops per pad is saved.

  python src/prey_detection/padding_sweep.py faces --prey_dir ../datasets/catswithprey --clean_dir <crawford>
  python src/prey_detection/padding_sweep.py vcache
  python src/prey_detection/padding_sweep.py run --pads "0.5,-0.3,0.8;0.5,-0.3,1.2" --augs base --epochs 15
"""
import argparse
import csv
import glob
import json
import os
import random
import sys
import time

import cv2
import numpy as np

SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CODE_DIR = os.path.dirname(SRC)
sys.path.insert(0, SRC)
from crop import make_prey_crop  # noqa: E402

DETECTOR = os.path.join(CODE_DIR, "models", "cat_face_gray.tflite")
TRACKER = os.path.join(CODE_DIR, "config", "bytetrack_relaxed.yaml")
IMG_EXT = (".jpg", ".jpeg", ".png")

# Training setups for the classifier. Only these options act on classification training in Ultralytics
# (RandomResizedCrop area 'scale', flips, HSV jitter, random erasing, auto-augment).
AUGS = {
    "base": dict(fliplr=0.5, scale=0.0, hsv_h=0.0, hsv_s=0.0, hsv_v=0.0, erasing=0.0, auto_augment="randaugment"),
    "noauto": dict(fliplr=0.5, scale=0.0, hsv_h=0.0, hsv_s=0.0, hsv_v=0.0, erasing=0.0, auto_augment=None),
    "bright": dict(fliplr=0.5, scale=0.0, hsv_h=0.0, hsv_s=0.0, hsv_v=0.4, erasing=0.0, auto_augment="randaugment"),
    "scale": dict(fliplr=0.5, scale=0.2, hsv_h=0.0, hsv_s=0.0, hsv_v=0.0, erasing=0.0, auto_augment="randaugment"),
    "erase": dict(fliplr=0.5, scale=0.0, hsv_h=0.0, hsv_s=0.0, hsv_v=0.0, erasing=0.2, auto_augment="randaugment"),
}


def dhash(img, size=8):
    g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (size + 1, size))
    return int("".join("1" if b else "0" for b in (g[:, 1:] > g[:, :-1]).ravel()), 2)


def group_near_duplicates(hashes, max_dist=6):
    """Union-find over images whose dHash differs in <= max_dist bits (frames of one scene, resized copies)."""
    parent = list(range(len(hashes)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(hashes)):
        for j in range(i + 1, len(hashes)):
            if bin(hashes[i] ^ hashes[j]).count("1") <= max_dist:
                parent[find(i)] = find(j)
    return [find(i) for i in range(len(hashes))]


WORK = None  # set in main()


def load_detector():
    import io, contextlib
    from models import CatFlapPipeline
    with contextlib.redirect_stdout(io.StringIO()):
        p = CatFlapPipeline(detector_path=DETECTOR, classifier_path=None)
    p.tracker = TRACKER
    return p


def cmd_faces(a):
    det = load_detector()
    prey = sorted(f for f in glob.glob(os.path.join(a.prey_dir, "**", "*"), recursive=True) if f.lower().endswith(IMG_EXT))
    clean = sorted(f for f in glob.glob(os.path.join(a.clean_dir, "CAT_*", "*.jpg")))
    random.seed(42)
    random.shuffle(clean)
    out = {"prey": [], "clean": []}
    sources = [("prey", prey, None, "catswithprey"), ("clean", clean, a.n_clean, "crawford")]
    for d in a.extra_clean or []:
        extra = sorted(f for f in glob.glob(os.path.join(d, "**", "*"), recursive=True) if f.lower().endswith(IMG_EXT))
        sources.append(("clean", extra, None, os.path.basename(os.path.normpath(d))))
    for label, files, limit, src in sources:
        before = len(out[label])
        dropped = {"no_face": 0, "multi_face": 0, "unreadable": 0}
        for f in files:
            if limit and len(out[label]) - before >= limit:
                break
            img = cv2.imread(f)
            if img is None:
                dropped["unreadable"] += 1
                continue
            res = det.run_detector(img, track=False)
            boxes = [] if res is None or res.boxes is None else \
                [b for b, c in zip(res.boxes.xyxy.cpu().numpy().tolist(), res.boxes.conf.cpu().numpy().tolist()) if c >= a.conf]
            if not boxes:
                dropped["no_face"] += 1
                continue
            if len(boxes) > 1:
                dropped["multi_face"] += 1  # a second cat may not carry the prey -> label not reliable
                continue
            out[label].append({"file": f, "box": [round(v, 1) for v in boxes[0]], "hash": dhash(img), "src": src})
        print(f"{label} ({src}): kept {len(out[label]) - before}, dropped {dropped}")
    # train/val split by near-duplicate groups (same group never in both)
    for label in out:
        groups = group_near_duplicates([r["hash"] for r in out[label]])
        ids = sorted(set(groups))
        random.Random(42).shuffle(ids)
        val_ids = set(ids[: max(1, int(len(ids) * a.val_ratio))])
        for r, g in zip(out[label], groups):
            r["split"] = "val" if g in val_ids else "train"
            r["group"] = g
        n_val = sum(r["split"] == "val" for r in out[label])
        print(f"{label}: {len(ids)} groups, train {len(out[label]) - n_val}, val {n_val}")
    os.makedirs(a.work, exist_ok=True)
    with open(os.path.join(a.work, "faces.json"), "w") as f:
        json.dump(out, f)


def video_list():
    vids = []
    for p in sorted(glob.glob(os.path.join(CODE_DIR, "videos", "veo", "*", "*.mp4"))):
        name = os.path.splitext(os.path.basename(p))[0]
        label = os.path.basename(os.path.dirname(p))
        ann = os.path.join(CODE_DIR, "videos", "veo", "annotations", f"{label}__{name}.json")
        vids.append((p, label, ann if os.path.exists(ann) else None))
    for p in sorted(glob.glob(os.path.join(CODE_DIR, "videos", "legacy", "*", "*.mp4"))):
        vids.append((p, os.path.basename(os.path.dirname(p)), None))
    return vids


def iter_frames(path, fps=8.0):
    cap = cv2.VideoCapture(path)
    src = cap.get(cv2.CAP_PROP_FPS) or 24.0
    step, nxt, i = src / fps, 0.0, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i >= nxt - 1e-6:
            yield i, i / src, frame
            nxt += step
        i += 1
    cap.release()


def cmd_vcache(a):
    det = load_detector()
    out = []
    for path, label, ann in video_list():
        det.detector.predictor = None  # fresh tracker per video
        meta = json.load(open(ann)) if ann else None
        cats = len(meta["cats"]) if meta else (2 if "two" in os.path.basename(path) else 1)
        prey_iv = meta["cats"][0]["prey"] if meta and cats == 1 else None
        dets = []
        for idx, t, frame in iter_frames(path):
            res = det.run_detector(frame, track=True)
            if res is None or res.boxes is None or res.boxes.id is None:
                continue
            for b, tid in zip(res.boxes.xyxy.cpu().numpy().tolist(), res.boxes.id.int().cpu().tolist()):
                # frame label only for single-cat videos: prey if inside an annotated prey interval
                if label == "no_prey":
                    fl = 0
                elif prey_iv is not None:
                    fl = int(any(s <= t <= e for s, e in prey_iv))
                else:
                    fl = None
                dets.append({"frame": idx, "t": round(t, 3), "track": tid, "box": [round(v, 1) for v in b], "label": fl})
        out.append({"path": path, "label": label, "cats": cats, "dets": dets})
        print(f"{os.path.relpath(path, CODE_DIR)}: {len(dets)} face detections")
    with open(os.path.join(a.work, "videos.json"), "w") as f:
        json.dump(out, f)


def auc(pos, neg):
    if not pos or not neg:
        return float("nan")
    s = np.concatenate([pos, neg])
    r = s.argsort().argsort().astype(float) + 1
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def recall_at_fpr(pos, neg, fpr=0.05):
    if not pos or not neg:
        return float("nan")
    thr = np.quantile(neg, 1 - fpr)
    return float(np.mean(np.asarray(pos) > thr))


def build_crops(faces, pad, d):
    for split in ("train", "val"):
        for label in ("clean", "prey"):
            os.makedirs(os.path.join(d, split, label), exist_ok=True)
    sheet = []
    for label, rows in faces.items():
        for k, r in enumerate(rows):
            img = cv2.imread(r["file"])
            crop = make_prey_crop(img, r["box"], pad, "grayscale")
            if crop is None:
                continue
            name = f"{k:05d}.jpg"
            cv2.imwrite(os.path.join(d, r["split"], label, name), crop)
            if label == "prey" and r["split"] == "val" and len(sheet) < 24:
                sheet.append(cv2.resize(crop, (160, 160)))
    if sheet:
        while len(sheet) % 8:
            sheet.append(np.zeros((160, 160, 3), np.uint8))
        cv2.imwrite(d + "_prey_val_sheet.jpg", np.vstack([np.hstack(sheet[i:i + 8]) for i in range(0, len(sheet), 8)]))


def prey_probs(model, imgs, imgsz):
    pi = [i for i, n in model.names.items() if "prey" in n][0]
    out = []
    for i in range(0, len(imgs), 64):
        for r in model.predict(imgs[i:i + 64], imgsz=imgsz, verbose=False, device="cpu"):
            out.append(float(r.probs.data[pi]))
    return out


def eval_videos(model, videos, pad, imgsz, history=5):
    frame_pos, frame_neg, decisions = [], [], []
    for v in videos:
        by_frame = {}
        for dd in v["dets"]:
            by_frame.setdefault(dd["frame"], []).append(dd)
        crops, meta = [], []
        cap = cv2.VideoCapture(v["path"])
        i = 0
        while by_frame:
            ok, frame = cap.read()
            if not ok:
                break
            if i in by_frame:
                for dd in by_frame.pop(i):
                    c = make_prey_crop(frame, dd["box"], pad, "grayscale")
                    if c is not None:
                        crops.append(c)
                        meta.append(dd)
            i += 1
        cap.release()
        probs = prey_probs(model, crops, imgsz) if crops else []
        tracks = {}
        peak = 0.0
        for dd, p in zip(meta, probs):
            if dd["label"] == 1:
                frame_pos.append(p)
            elif dd["label"] == 0:
                frame_neg.append(p)
            h = tracks.setdefault(dd["track"], [])
            h.append(p)
            peak = max(peak, float(np.mean(h[-history:])))
        decisions.append((os.path.basename(v["path"]), v["label"], peak))
    return frame_pos, frame_neg, decisions


WEB_DIR = "C:/BachelorThesis/datasets/web_prey"


def web_eval(model, pad, imgsz, clean_neg):
    """Real photos (Openverse, reviewed by hand): prey recall at the threshold that gives 5 % false positives
    on the clean val crops, and AUC against hard negatives (cats with toy / computer mice)."""
    lab_p = os.path.join(WEB_DIR, "labels.json")
    if not os.path.exists(lab_p):
        return {}
    own = os.path.join(WORK, "web_faces.json")  # boxes of this work dir's detector (see cmd_webfaces)
    if os.path.exists(own):
        sets = json.load(open(own))
    else:
        faces, lab = json.load(open(os.path.join(WEB_DIR, "faces.json"))), json.load(open(lab_p))
        sets = {k: [faces[i] for i in lab[k]] for k in ("prey", "hardneg")}
    crops = lambda rs: [c for c in (make_prey_crop(cv2.imread(r["file"]), r["box"], pad, "grayscale") for r in rs) if c is not None]
    wp, wn = prey_probs(model, crops(sets["prey"]), imgsz), prey_probs(model, crops(sets["hardneg"]), imgsz)
    thr = np.quantile(clean_neg, 0.95)
    return {"web_rec@5": round(float(np.mean(np.array(wp) > thr)), 4), "web_auc_hardneg": round(auc(wp, wn), 4),
            "web_hardneg_fp@5": round(float(np.mean(np.array(wn) > thr)), 4)}


def cmd_webfaces(a):
    """Re-detects the hand-labelled web photos with --detector -> <work>/web_faces.json"""
    det = load_detector()
    faces, lab = json.load(open(os.path.join(WEB_DIR, "faces.json"))), json.load(open(os.path.join(WEB_DIR, "labels.json")))
    out = {}
    for k in ("prey", "hardneg"):
        out[k] = []
        for i in lab[k]:
            img = cv2.imread(faces[i]["file"])
            res = det.run_detector(img, track=False)
            b = [] if res is None or res.boxes is None else                 [x for x, c in zip(res.boxes.xyxy.cpu().numpy().tolist(), res.boxes.conf.cpu().numpy().tolist()) if c >= 0.4]
            if len(b) == 1:
                out[k].append({"file": faces[i]["file"], "box": [round(v, 1) for v in b[0]]})
        print(f"web {k}: {len(out[k])}/{len(lab[k])} with exactly one face")
    with open(os.path.join(a.work, "web_faces.json"), "w") as f:
        json.dump(out, f)


def cmd_evalweb(a):
    """Adds the web metrics for already trained runs -> <work>/web_eval.csv"""
    from ultralytics import YOLO
    rows = []
    for w in sorted(glob.glob(os.path.join(a.work, "runs", "*", "weights", "best.pt"))):
        name = w.split(os.sep)[-3]
        pad = tuple(float(x) for x in name.split("__")[0][4:].split("_"))
        imgsz = int(name.split("__")[2])
        m = YOLO(w)
        vn = [cv2.imread(f) for f in sorted(glob.glob(os.path.join(a.work, name.split("__")[0], "val", "clean", "*.jpg")))]
        r = {"name": name, **web_eval(m, pad, imgsz, prey_probs(m, vn, imgsz))}
        print(r)
        rows.append(r)
    with open(os.path.join(a.work, "web_eval.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def cmd_run(a):
    from ultralytics import YOLO
    faces = json.load(open(os.path.join(a.work, "faces.json")))
    videos = json.load(open(os.path.join(a.work, "videos.json")))
    pads = [tuple(float(x) for x in p.split(",")) for p in a.pads.split(";")]
    csv_path = os.path.join(a.work, "sweep.csv")
    new = not os.path.exists(csv_path)
    for pad in pads:
        tag = "pad_" + "_".join(f"{x:+.2f}" for x in pad)
        data_dir = os.path.join(a.work, tag)
        if not os.path.isdir(os.path.join(data_dir, "val")):
            build_crops(faces, pad, data_dir)
        for aug in a.augs.split(","):
            for imgsz, seed in [(int(s), int(sd)) for s in str(a.imgsz).split(",") for sd in str(a.seeds).split(",")]:
                name = f"{tag}__{aug}__{imgsz}__e{a.epochs}" + (f"__s{seed}" if seed else "")
                t0 = time.time()
                model = YOLO("yolo26n-cls.pt")
                model.train(data=data_dir, epochs=a.epochs, imgsz=imgsz, batch=32, device="cpu", workers=8,
                            patience=a.patience, project=os.path.join(a.work, "runs"), name=name, exist_ok=True,
                            plots=False, verbose=False, seed=seed, deterministic=True, **AUGS[aug])
                best = YOLO(os.path.join(a.work, "runs", name, "weights", "best.pt"))
                vp = [cv2.imread(f) for f in sorted(glob.glob(os.path.join(data_dir, "val", "prey", "*.jpg")))]
                vn = [cv2.imread(f) for f in sorted(glob.glob(os.path.join(data_dir, "val", "clean", "*.jpg")))]
                ip, ineg = prey_probs(best, vp, imgsz), prey_probs(best, vn, imgsz)
                fpos, fneg, dec = eval_videos(best, videos, pad, imgsz)
                thr = max([p for _, l, p in dec if l == "no_prey"], default=0.0) + 1e-3  # every no_prey video passes
                caught = sum(1 for _, l, p in dec if l == "with_prey" and p >= thr)
                n_prey_v = sum(1 for _, l, _ in dec if l == "with_prey")
                row = {"name": name, "pad": pad, "aug": aug, "imgsz": imgsz, "seed": seed, "epochs": a.epochs,
                       "img_auc": round(auc(ip, ineg), 4), "img_rec@5": round(recall_at_fpr(ip, ineg), 4),
                       "img_acc@0.5": round((np.mean(np.array(ip) >= .5) * len(ip) + np.mean(np.array(ineg) < .5) * len(ineg)) / (len(ip) + len(ineg)), 4),
                       "vid_frame_auc": round(auc(fpos, fneg), 4), "vid_frame_rec@5": round(recall_at_fpr(fpos, fneg), 4),
                       "pass_all_thr": round(thr, 3), "prey_videos_locked": f"{caught}/{n_prey_v}",
                       **web_eval(best, pad, imgsz, ineg),
                       "minutes": round((time.time() - t0) / 60, 1)}
                print("RESULT", json.dumps(row))
                with open(os.path.join(a.work, name + "_videos.json"), "w") as f:
                    json.dump(dec, f, indent=0)
                with open(csv_path, "a", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(row.keys()))
                    if new:
                        w.writeheader()
                        new = False
                    w.writerow(row)


def main():
    global DETECTOR, WORK
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--work", default="C:/BachelorThesis/datasets/prey_sweep")
    p.add_argument("--detector", default=DETECTOR, help="face detector the crops are fitted to (as on the Pi)")
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("faces")
    f.add_argument("--prey_dir", required=True)
    f.add_argument("--clean_dir", required=True)
    f.add_argument("--n_clean", type=int, default=1200, help="Crawford images")
    f.add_argument("--extra_clean", nargs="*", help="folders with real cat photos without prey (e.g. web_clean)")
    f.add_argument("--conf", type=float, default=0.4)
    f.add_argument("--val_ratio", type=float, default=0.2)
    sub.add_parser("vcache")
    sub.add_parser("evalweb")
    sub.add_parser("webfaces")
    r = sub.add_parser("run")
    r.add_argument("--pads", required=True, help="'sides,top,bottom;...' relative to the face box")
    r.add_argument("--augs", default="base", help=f"comma list of {list(AUGS)}")
    r.add_argument("--imgsz", default="224", help="comma list")
    r.add_argument("--epochs", type=int, default=15)
    r.add_argument("--seeds", default="0", help="comma list; several seeds show the run-to-run noise")
    r.add_argument("--patience", type=int, default=8)
    a = p.parse_args()
    os.makedirs(a.work, exist_ok=True)
    DETECTOR, WORK = a.detector, a.work
    {"faces": cmd_faces, "vcache": cmd_vcache, "run": cmd_run, "evalweb": cmd_evalweb, "webfaces": cmd_webfaces}[a.cmd](a)


if __name__ == "__main__":
    main()
