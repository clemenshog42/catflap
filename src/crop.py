"""Geometry of the segmentation crop (shared by the pipeline, the evaluation and the overlay videos).

The face box of the detector is extended relative to its size: to the sides, upwards (negative = into the box)
and downwards, where the prey is carried. The values match the box shape of the greyscale face detector
cat_face.pt, so that the crops look like the crops the segmentation model was trained on.
"""

CROP_PAD = (0.56, -0.47, 1.06)  # (sides, top, bottom), relative to the width / height of the face box


def crop_region(box, img_w, img_h, pad=CROP_PAD):
    """Returns the crop rectangle (x1, y1, x2, y2), clipped to the image, and whether the extended box
    lies completely inside the image. If it does not, part of the area where prey would be is missing."""
    x1, y1, x2, y2 = map(float, box)
    fw, fh = x2 - x1, y2 - y1
    pw, pt, pb = pad
    ex1, ey1 = x1 - fw * pw, y1 - fh * pt
    ex2, ey2 = x2 + fw * pw, y2 + fh * pb
    inside = ex1 >= 0 and ey1 >= 0 and ex2 <= img_w and ey2 <= img_h
    cx1, cy1 = max(0, int(ex1)), max(0, int(ey1))
    cx2, cy2 = min(int(img_w), int(ex2)), min(int(img_h), int(ey2))
    cy1 = min(cy2 - 1, cy1)
    return (cx1, cy1, cx2, cy2), inside


def make_prey_crop(frame, box, pad=CROP_PAD, color_mode="grayscale", apply_clahe=False):
    """The image the prey model sees: the extended face box (crop_region), padded to a square with black
    borders, converted to the colour mode. Used by the pipeline (models.py) and to build training crops
    (prey_detection/padding_sweep.py), so both are identical. Returns a 3-channel BGR image or None."""
    import cv2  # local import: crop_region is also used without OpenCV-heavy callers

    h, w = frame.shape[:2]
    (x1, y1, x2, y2), _ = crop_region(box, w, h, pad)
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    ch, cw = crop.shape[:2]
    m = max(ch, cw)
    top, left = (m - ch) // 2, (m - cw) // 2
    square = cv2.copyMakeBorder(crop, top, m - ch - top, left, m - cw - left, cv2.BORDER_CONSTANT, value=[0, 0, 0])
    if square.ndim == 2:
        square = cv2.cvtColor(square, cv2.COLOR_GRAY2BGR)
    if apply_clahe:
        gray = cv2.cvtColor(square, cv2.COLOR_BGR2GRAY)
        gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    if color_mode == "grayscale":
        return cv2.cvtColor(cv2.cvtColor(square, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    return square
