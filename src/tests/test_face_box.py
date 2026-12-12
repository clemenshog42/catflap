import unittest
import numpy as np
from face_detection.dataset_builder import face_box_from_keypoints


def upright_face(cx=300, cy=200, d=60):
    """9 Crawford keypoints of an upright face: eyes d apart, mouth 0.9 d below, ears above."""
    le, re_ = (cx - d / 2, cy), (cx + d / 2, cy)
    mouth = (cx, cy + 0.9 * d)
    l_ear = [(cx - 1.1 * d, cy - 0.6 * d), (cx - 0.9 * d, cy - 1.6 * d), (cx - 0.3 * d, cy - 0.9 * d)]
    r_ear = [(cx + 0.3 * d, cy - 0.9 * d), (cx + 0.9 * d, cy - 1.6 * d), (cx + 1.1 * d, cy - 0.6 * d)]
    return np.array([le, re_, mouth, *l_ear, *r_ear])


def rotate(pts, deg, centre):
    a = np.radians(deg)
    r = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return (pts - centre) @ r.T + centre


class TestFaceBox(unittest.TestCase):
    def test_symmetric_around_the_face(self):
        x1, y1, x2, y2 = face_box_from_keypoints(upright_face(), 640, 480, pad=0)
        self.assertAlmostEqual((x1 + x2) / 2, 300, delta=1)  # centred between the eyes
        self.assertLessEqual(y1, 200 - 0.9 * 60)  # reaches the ear bases
        self.assertGreater(y1, 200 - 1.6 * 60)  # but not the ear tips
        self.assertGreaterEqual(y2, 200 + (0.9 + 0.35) * 60 - 1)  # chin below the mouth

    def test_ear_point_order_does_not_matter(self):
        pts = upright_face()
        swapped = pts.copy()
        swapped[[3, 5]] = pts[[5, 3]]  # inner/outer base of the left ear swapped
        self.assertEqual(face_box_from_keypoints(pts, 640, 480), face_box_from_keypoints(swapped, 640, 480))

    def test_include_ears_reaches_the_tips(self):
        _, y1, _, _ = face_box_from_keypoints(upright_face(), 640, 480, include_ears=True, pad=0)
        self.assertLessEqual(y1, 200 - 1.6 * 60 + 1)

    def test_tilted_head_still_covers_chin_and_cheeks(self):
        pts = rotate(upright_face(), 30, np.array([300, 200]))
        x1, y1, x2, y2 = face_box_from_keypoints(pts, 640, 480, pad=0)
        chin = rotate(np.array([[300, 200 + 1.25 * 60]]), 30, np.array([300, 200]))[0]
        self.assertTrue(x1 <= chin[0] <= x2 and y1 <= chin[1] <= y2 + 1)

    def test_clipped_to_image_and_invalid_input(self):
        x1, y1, x2, y2 = face_box_from_keypoints(upright_face(cx=20, cy=60), 640, 480)
        self.assertEqual((x1, y1), (0, 0))
        self.assertIsNone(face_box_from_keypoints(np.zeros((9, 2)), 640, 480))  # eyes on top of each other
        self.assertIsNone(face_box_from_keypoints(np.zeros((5, 2)), 640, 480))


if __name__ == "__main__":
    unittest.main()
