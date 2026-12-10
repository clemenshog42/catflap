import unittest
from training import FaceTrainer


class TestFaceTrainer(unittest.TestCase):
    def test_unlocks_on_third_sighting(self):
        t = FaceTrainer(required=3, window=10.0, min_conf=0.25)
        self.assertFalse(t.update(0.5, now=0.0))
        self.assertFalse(t.update(0.0, now=0.5))   # frame without a face
        self.assertFalse(t.update(0.3, now=1.0))
        self.assertTrue(t.update(0.7, now=2.0))
        self.assertEqual(t.count, 3)

    def test_old_sightings_expire(self):
        t = FaceTrainer(required=3, window=10.0)
        t.update(0.9, now=0.0)
        t.update(0.9, now=1.0)
        self.assertFalse(t.update(0.9, now=12.0))  # the first two are older than 10 s
        self.assertEqual(t.count, 1)

    def test_low_confidence_does_not_count(self):
        t = FaceTrainer(required=2, min_conf=0.25)
        t.update(0.24, now=0.0)
        self.assertFalse(t.update(0.1, now=0.1))
        self.assertEqual(t.count, 0)

    def test_reset(self):
        t = FaceTrainer(required=2)
        t.update(0.9, now=0.0)
        t.reset()
        self.assertFalse(t.update(0.9, now=0.1))


if __name__ == '__main__':
    unittest.main()
