import unittest
import cv2
import numpy as np
from crop import crop_region, make_prey_crop, CROP_PAD


def old_crop(frame, box, pad, color_mode, clahe):
    """The crop code models.run_prey_detector had before make_prey_crop existed."""
    h, w = frame.shape[:2]
    (x1, y1, x2, y2), _ = crop_region(box, w, h, pad)
    crop = frame[y1:y2, x1:x2]
    ch, cw = crop.shape[:2]
    m = max(ch, cw)
    t, l = (m - ch) // 2, (m - cw) // 2
    sq = cv2.copyMakeBorder(crop, t, m - ch - t, l, m - cw - l, cv2.BORDER_CONSTANT, value=[0, 0, 0])
    if clahe:
        g = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(cv2.cvtColor(sq, cv2.COLOR_BGR2GRAY))
        return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    if color_mode == "grayscale":
        return cv2.cvtColor(cv2.cvtColor(sq, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    return sq


class TestMakePreyCrop(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.frame = rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)

    def test_same_as_old_pipeline_crop(self):
        for box in [(250, 150, 350, 250), (0, 0, 80, 60), (560, 400, 640, 480), (300, 100, 420, 180)]:
            for pad in [CROP_PAD, (0.2, 0.0, 1.0), (0.0, 0.0, 0.0)]:
                for mode, clahe in [("grayscale", False), ("rgb", False), ("grayscale", True)]:
                    np.testing.assert_array_equal(make_prey_crop(self.frame, box, pad, mode, clahe),
                                                  old_crop(self.frame, box, pad, mode, clahe))

    def test_square_three_channel_output(self):
        c = make_prey_crop(self.frame, (250, 150, 350, 250), (0.0, 0.0, 1.0))
        self.assertEqual(c.shape, (200, 200, 3))


if __name__ == "__main__":
    unittest.main()
