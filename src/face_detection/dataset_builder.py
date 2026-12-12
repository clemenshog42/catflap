import hashlib
import os
import cv2
import numpy as np
import shutil
import random
import yaml
import argparse
from multiprocessing import Pool
from tqdm import tqdm
from ultralytics import YOLO

def to_yolo_bbox(x1, y1, x2, y2, img_w, img_h):
    x_center = ((x1 + x2) / 2) / img_w
    y_center = ((y1 + y2) / 2) / img_h
    w = abs(x2 - x1) / img_w
    h = abs(y2 - y1) / img_h
    return x_center, y_center, w, h

# Crawford cat dataset (.cat files): 9 keypoints in this order
L_EYE, R_EYE, MOUTH = 0, 1, 2
EAR_BASES = (3, 5, 6, 8)  # Left Ear-1/-3, Right Ear-1/-3 (bases of both ears)
EAR_TIPS = (4, 7)         # Left Ear-2, Right Ear-2


def face_box_from_keypoints(coords, img_w, img_h, cheek=1.25, chin=0.35, include_ears=False, pad=0.05):
    """Symmetric cat face box from the 9 Crawford keypoints. Returns (x1, y1, x2, y2) or None.

    Works in the face's own frame, so tilted heads get the right box: x runs from the left to the right eye,
    y from the eyes towards the mouth, both in units of the eye distance d.
      - cheeks: +-cheek*d from the point between the eyes (a cat face is ~2.5 eye distances wide)
      - chin:   chin*d below the mouth point (the mouth point sits above the chin)
      - top:    the ear bases (forehead), or the ear tips with include_ears
    All ear points are used together, so the order of the points within an ear does not matter (this made the
    old box lopsided: it took the inner base of one ear and the outer base of the other).
    The axis-aligned box around these points is grown by pad (share of its size) on every side and clipped.
    """
    pts = np.asarray(coords, dtype=float)
    if pts.shape != (9, 2):
        return None
    le, re_, mouth = pts[L_EYE], pts[R_EYE], pts[MOUTH]
    centre = (le + re_) / 2
    d = np.linalg.norm(re_ - le)
    if d < 2:
        return None
    ux = (re_ - le) / d                       # along the eyes
    uy = np.array([-ux[1], ux[0]])            # perpendicular ...
    if np.dot(mouth - centre, uy) < 0:        # ... pointing towards the mouth
        uy = -uy
    mouth_y = np.dot(mouth - centre, uy)
    if mouth_y <= 0:
        return None

    chin_pt = mouth + uy * chin * d
    cheek_y = mouth_y * 0.6                   # cheeks are widest a bit above the mouth
    cheeks = [centre + ux * s * cheek * d + uy * cheek_y for s in (-1, 1)]
    top = list(pts[list(EAR_BASES)]) + (list(pts[list(EAR_TIPS)]) if include_ears else [])
    hull = np.array([le, re_, mouth, chin_pt, *cheeks, *top])

    x1, y1 = hull.min(axis=0)
    x2, y2 = hull.max(axis=0)
    pw, ph = (x2 - x1) * pad, (y2 - y1) * pad
    x1, y1 = max(0, int(round(x1 - pw))), max(0, int(round(y1 - ph)))
    x2, y2 = min(img_w, int(round(x2 + pw))), min(img_h, int(round(y2 + ph)))
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    return x1, y1, x2, y2


def _prepare_image(img, color_mode, apply_clahe):
    """Colour conversion and optional CLAHE, as the training images should look."""
    if color_mode == "grayscale":
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if apply_clahe:
            img = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(img)
    elif apply_clahe:
        l, a, b = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2LAB))
        l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
        img = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)
    return img


def _process_annotation(job):
    """Worker: one image + .cat file -> image and YOLO label in the split folder. Returns 1 if kept, else 0."""
    img_path, cat_path, name, split_dir, color_mode, apply_clahe, box_args, max_size, preview_dir, class_id = job
    cv2.setNumThreads(1)  # parallel over images, not inside OpenCV
    try:
        with open(cat_path) as f:
            data = list(map(int, f.read().split()))
        coords = np.array(data[1:1 + 2 * data[0]], dtype=float).reshape(-1, 2)
    except (OSError, ValueError):
        return 0
    img = cv2.imread(img_path)
    if img is None:
        return 0
    h, w = img.shape[:2]
    box = face_box_from_keypoints(coords, w, h, **box_args)
    if box is None:
        return 0
    x_c, y_c, bw, bh = to_yolo_bbox(*box, w, h)  # normalised, so it stays valid after resizing

    img = _prepare_image(img, color_mode, apply_clahe)
    scale = max_size / max(h, w) if max_size and max(h, w) > max_size else 1.0
    if scale < 1.0:
        img = cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)

    cv2.imwrite(os.path.join(split_dir, "images", name), img)
    with open(os.path.join(split_dir, "labels", os.path.splitext(name)[0] + ".txt"), "w") as f:
        f.write(f"{class_id} {x_c:.6f} {y_c:.6f} {bw:.6f} {bh:.6f}\n")

    if preview_dir:
        # Box (green) and keypoints (eyes/mouth red, ears blue) for checking the labels by eye
        vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img.copy()
        b = [int(round(v * scale)) for v in box]
        cv2.rectangle(vis, tuple(b[:2]), tuple(b[2:]), (0, 255, 0), 2)
        for i, (px, py) in enumerate(coords * scale):
            cv2.circle(vis, (int(px), int(py)), 3, (0, 0, 255) if i < 3 else (255, 0, 0), -1)
        cv2.imwrite(os.path.join(preview_dir, name), vis)
    return 1


def _content_hashes(path):
    """md5 of the file bytes and a 64-bit difference hash (dHash) of the image, for duplicate detection."""
    with open(path, "rb") as f:
        data = f.read()
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return path, hashlib.md5(data).hexdigest(), None
    small = cv2.resize(img, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return path, hashlib.md5(data).hexdigest(), int("".join("1" if b else "0" for b in bits), 2)


def group_near_duplicates(hashes, max_dist=4):
    """Union-find over dHashes: images whose hashes differ in at most max_dist bits form one group
    (re-encoded or slightly resized copies). Returns one group id per hash."""
    n = len(hashes)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    arr = np.array([h if h is not None else 0 for h in hashes], dtype=np.uint64)
    valid = np.array([h is not None for h in hashes])
    for i in range(n):
        if not valid[i]:
            continue
        x = np.bitwise_xor(arr[i + 1:], arr[i])
        dist = np.unpackbits(x.view(np.uint8).reshape(-1, 8), axis=1).sum(axis=1)
        for j in np.nonzero((dist <= max_dist) & valid[i + 1:])[0]:
            a, b = find(i), find(i + 1 + int(j))
            if a != b:
                parent[a] = b
    return [find(i) for i in range(n)]


def split_groups(items, groups, splits, seed):
    """Splits items into train/val/test so that all items of one group land in the same split."""
    by_group = {}
    for item, g in zip(items, groups):
        by_group.setdefault(g, []).append(item)
    keys = sorted(by_group, key=lambda g: sorted(str(x) for x in by_group[g])[0])
    random.Random(seed).shuffle(keys)
    n_total = len(items)
    limits = (splits[0] * n_total, (splits[0] + splits[1]) * n_total)
    out, count = {"train": [], "val": [], "test": []}, 0
    for g in keys:
        name = "train" if count < limits[0] else "val" if count < limits[1] else "test"
        out[name].extend(by_group[g])
        count += len(by_group[g])
    return out


def build_dataset(input_dir, output_dir, source, model_path=None, color_mode="rgb", apply_clahe=False, splits=(0.8, 0.1, 0.1), class_id=0, class_name="cat_face", cheek=1.25, chin=0.35, include_ears=False, pad=0.05, preview=0, seed=42, max_size=640, workers=None):
    random.seed(seed)
    if os.path.isdir(output_dir):
        # Never mix with an older build (same file names, different boxes)
        shutil.rmtree(output_dir)
    preview_dir = os.path.join(output_dir, "preview")
    if preview:
        os.makedirs(preview_dir, exist_ok=True)
    # Create directories
    for split in ["train", "val", "test"]:
        os.makedirs(os.path.join(output_dir, split, "images"), exist_ok=True)
        os.makedirs(os.path.join(output_dir, split, "labels"), exist_ok=True)

    items = []
    
    if source == "annotation":
        # The Kaggle copy of the Crawford dataset holds most images twice (CAT_00..CAT_06 and cats/), some under
        # different names. Identical files (same md5) are kept once; near-duplicates (dHash distance <= 4) are
        # grouped and always put into the same split, so no image leaks from train into val or test.
        candidates = []
        for root, dirs, files in os.walk(input_dir):
            dirs.sort()
            for f in sorted(files):
                if f.lower().endswith(('.jpg', '.jpeg', '.png')):
                    img_path = os.path.join(root, f)
                    if os.path.exists(img_path + ".cat"):
                        candidates.append(img_path)
        with Pool(workers or os.cpu_count() or 1) as pool:
            hashed = pool.map(_content_hashes, candidates, chunksize=64)
        seen, names, hashes = set(), set(), []
        for img_path, md5, dh in hashed:
            if md5 in seen:
                continue
            seen.add(md5)
            f = os.path.basename(img_path)
            out_name = f if f not in names else f"{os.path.basename(os.path.dirname(img_path))}_{f}"
            names.add(out_name)
            items.append((img_path, img_path + ".cat", out_name))
            hashes.append(dh)
        groups = group_near_duplicates(hashes)
        print(f"Found {len(candidates)} images with .cat annotations, {len(items)} unique by content, "
              f"{len(set(groups))} groups after merging near-duplicates.")
    elif source == "model":
        if not model_path:
            raise ValueError("model_path must be provided when source='model'")
        model = YOLO(model_path)
        for root, _, files in os.walk(input_dir):
            for f in files:
                if f.lower().endswith(('.jpg', '.jpeg', '.png')):
                    items.append(os.path.join(root, f))
        print(f"Found {len(items)} images to process with model.")

    if source == "annotation":
        dataset_splits = split_groups(items, groups, splits, seed)
    else:
        random.shuffle(items)
        n_total = len(items)
        n_train = int(n_total * splits[0])
        n_val = int(n_total * splits[1])
        dataset_splits = {"train": items[:n_train], "val": items[n_train:n_train + n_val],
                          "test": items[n_train + n_val:]}
    print("Split: " + ", ".join(f"{k} {len(v)}" for k, v in dataset_splits.items()))

    channels = 1 if color_mode == "grayscale" else 3

    if source == "annotation":
        # Each image is independent: decode, convert, box, encode in parallel on all cores
        box_args = dict(cheek=cheek, chin=chin, include_ears=include_ears, pad=pad)
        jobs, k = [], 0
        for split_name, split_items in dataset_splits.items():
            for img_path, cat_path, out_name in split_items:
                jobs.append((img_path, cat_path, out_name, os.path.join(output_dir, split_name), color_mode,
                             apply_clahe, box_args, max_size, preview_dir if k < preview else None, class_id))
                k += 1
        workers = workers or os.cpu_count() or 1
        print(f"Processing {len(jobs)} images with {workers} workers...")
        kept = 0
        with Pool(workers) as pool:
            for ok in tqdm(pool.imap_unordered(_process_annotation, jobs, chunksize=16), total=len(jobs)):
                kept += ok
        print(f"Kept {kept}/{len(jobs)} images (skipped: unreadable image or invalid keypoints).")
        dataset_splits = {}  # done, skip the sequential loop below

    # source == "model": sequential, the detector runs on the GPU
    for split_name, split_items in dataset_splits.items():
        for img_path in tqdm(split_items, desc=f"Processing {split_name}"):
            img = cv2.imread(img_path)
            if img is None:
                continue
            h, w = img.shape[:2]
            img = _prepare_image(img, color_mode, apply_clahe)

            x_c, y_c, bw, bh = None, None, None, None
            if source == "model":
                results = model(str(img_path), verbose=False)[0]
                if len(results.boxes) > 0:
                    box = results.boxes.xyxy[0].cpu().numpy()
                    x1, y1, x2, y2 = box
                    x_c = ((x1 + x2) / 2) / w
                    y_c = ((y1 + y2) / 2) / h
                    bw = (x2 - x1) / w
                    bh = (y2 - y1) / h

            if x_c is not None:
                base_name = os.path.splitext(os.path.basename(img_path))[0]
                label_path = os.path.join(output_dir, split_name, "labels", f"{base_name}.txt")
                with open(label_path, "w") as f:
                    f.write(f"{class_id} {x_c:.6f} {y_c:.6f} {bw:.6f} {bh:.6f}\n")
                
                dst_img = os.path.join(output_dir, split_name, "images", os.path.basename(img_path))
                cv2.imwrite(dst_img, img)

    yaml_data = {
        "train": os.path.join(output_dir, "train", "images"),
        "val": os.path.join(output_dir, "val", "images"),
        "test": os.path.join(output_dir, "test", "images"),
        "channels": channels,
        "nc": 1,
        "names": [class_name]
    }
    yaml_path = os.path.join(output_dir, "dataset.yaml")
    with open(yaml_path, "w") as f:
        yaml.dump(yaml_data, f)
        
    print(f"✅ Dataset YAML created at: {yaml_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", required=True, help="Input directory of images")
    parser.add_argument("--output_dir", required=True, help="Output directory for YOLO dataset")
    parser.add_argument("--source", choices=["annotation", "model"], required=True, help="Source of annotations")
    parser.add_argument("--model_path", help="Path to YOLO model if source is 'model'")
    parser.add_argument("--color", choices=["rgb", "grayscale"], default="rgb", help="Color mode")
    parser.add_argument("--apply_clahe", action="store_true", help="Apply Contrast Limited Adaptive Histogram Equalization (CLAHE)")
    # Face box from the keypoints (source=annotation), in units of the eye distance, see face_box_from_keypoints
    parser.add_argument("--cheek", type=float, default=1.25, help="Half face width from the point between the eyes, in eye distances")
    parser.add_argument("--chin", type=float, default=0.35, help="Chin below the mouth point, in eye distances")
    parser.add_argument("--include_ears", action="store_true", help="Box up to the ear tips instead of the ear bases")
    parser.add_argument("--pad", type=float, default=0.05, help="Extra margin on every side, share of the box size")
    parser.add_argument("--preview", type=int, default=0, help="Save the first N images with box and keypoints to <output_dir>/preview")
    parser.add_argument("--seed", type=int, default=42, help="Seed for the train/val/test split")
    parser.add_argument("--max_size", type=int, default=640, help="Shrink images whose long side is larger (0 = keep size); labels are relative, so they stay valid")
    parser.add_argument("--workers", type=int, default=None, help="Parallel processes (default: all CPU cores)")

    args = parser.parse_args()
    build_dataset(args.input_dir, args.output_dir, args.source, args.model_path, args.color, args.apply_clahe,
                  cheek=args.cheek, chin=args.chin, include_ears=args.include_ears, pad=args.pad,
                  preview=args.preview, seed=args.seed, max_size=args.max_size, workers=args.workers)
