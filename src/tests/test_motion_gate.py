import unittest
import numpy as np
from motion import MotionDetector, MotionGate, IdleProbe


def scene(brightness=80, rect_x=None):
    """640x480 BGR frame with some texture and an optional bright 'cat' rectangle."""
    frame = np.full((480, 640, 3), brightness, dtype=np.uint8)
    frame[100:140, 50:600] = brightness + 40  # static structure (flap frame)
    if rect_x is not None:
        frame[200:360, rect_x:rect_x + 160] = 230
    return frame


class TestMotionDetector(unittest.TestCase):
    def test_static_scene_has_no_motion(self):
        md = MotionDetector()
        results = [md.has_motion(scene()) for _ in range(20)]
        self.assertFalse(any(results))

    def test_moving_object_is_motion_after_two_checks(self):
        md = MotionDetector()
        for _ in range(5):
            md.has_motion(scene())
        self.assertFalse(md.has_motion(scene(rect_x=100)))  # first check: not yet
        self.assertTrue(md.has_motion(scene(rect_x=140)))   # still there: motion
        self.assertGreater(md.last_blob, 0.05)

    def test_single_frame_flicker_is_no_motion(self):
        md = MotionDetector()
        for _ in range(5):
            md.has_motion(scene())
        results = [md.has_motion(scene(rect_x=100)), md.has_motion(scene()), md.has_motion(scene())]
        self.assertFalse(any(results))

    def test_small_object_like_a_leaf_is_no_motion(self):
        md = MotionDetector()
        for _ in range(5):
            md.has_motion(scene())
        results = []
        for i in range(10):  # 24x24 px leaf moving across the image
            f = scene()
            f[300:324, 100 + 30 * i:124 + 30 * i] = 230
            results.append(md.has_motion(f))
        self.assertFalse(any(results))

    def test_sudden_light_change_resets_background(self):
        md = MotionDetector()
        for _ in range(5):
            md.has_motion(scene(brightness=60))
        results = [md.has_motion(scene(brightness=140)) for _ in range(5)]  # lights on / sun
        self.assertFalse(any(results))
        self.assertEqual(md.light_resets, 1)

    def test_slow_brightness_ramp_is_no_motion(self):
        md = MotionDetector()
        results = [md.has_motion(scene(brightness=60 + i)) for i in range(60)]  # +1 grey level per frame
        self.assertFalse(any(results))

    def test_four_channel_camera_frame(self):
        md = MotionDetector()
        md.has_motion(np.zeros((480, 640, 4), dtype=np.uint8))
        frame = np.zeros((480, 640, 4), dtype=np.uint8)
        frame[100:300, 100:300] = 255
        md.has_motion(frame)
        self.assertTrue(md.has_motion(frame))

    def test_lores_grey_input_matches_bgr_input(self):
        """The Pi feeds the Y plane of the 160x120 lores stream; the result must match the BGR path."""
        import cv2
        bgr, grey = MotionDetector(), MotionDetector()
        frames = [scene()] * 5 + [scene(rect_x=x) for x in (100, 140, 180)] + [scene()] * 3
        for f in frames:
            y = cv2.cvtColor(cv2.resize(f, (160, 120), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
            self.assertEqual(bgr.has_motion(f), grey.has_motion_gray(y))
            self.assertAlmostEqual(bgr.last_blob, grey.last_blob, places=3)

    def test_grey_input_of_other_size_is_resized(self):
        md = MotionDetector()
        md.has_motion_gray(np.zeros((240, 320), dtype=np.uint8))
        f = np.zeros((240, 320), dtype=np.uint8)
        f[50:200, 50:200] = 255
        md.has_motion_gray(f)
        self.assertTrue(md.has_motion_gray(f))


class TestMotionGate(unittest.TestCase):
    def test_starts_idle_and_wakes_on_motion(self):
        gate = MotionGate(idle_after=5.0)
        self.assertEqual(gate.mode, MotionGate.IDLE)
        mode, changed = gate.step(True, False, now=0.0)
        self.assertEqual(mode, MotionGate.ACTIVE)
        self.assertTrue(changed)

    def test_stays_active_while_cats_are_tracked(self):
        gate = MotionGate(idle_after=5.0)
        gate.step(True, False, now=0.0)
        # Cat sits still in front of the flap: no motion, but still tracked
        mode, _ = gate.step(False, True, now=60.0)
        self.assertEqual(mode, MotionGate.ACTIVE)

    def test_goes_idle_only_after_tracks_empty_and_quiet(self):
        gate = MotionGate(idle_after=5.0)
        gate.step(True, False, now=0.0)
        self.assertEqual(gate.step(False, False, now=4.9)[0], MotionGate.ACTIVE)
        mode, changed = gate.step(False, False, now=5.0)
        self.assertEqual(mode, MotionGate.IDLE)
        self.assertTrue(changed)

    def test_motion_resets_idle_timer(self):
        gate = MotionGate(idle_after=5.0)
        gate.step(True, False, now=0.0)
        gate.step(True, False, now=4.0)
        self.assertEqual(gate.step(False, False, now=8.0)[0], MotionGate.ACTIVE)
        self.assertEqual(gate.step(False, False, now=9.0)[0], MotionGate.IDLE)


class TestIdleProbe(unittest.TestCase):
    def test_weak_face_on_empty_scene_does_not_wake(self):
        # What the Pi saw all day: the detector reports a 0.12-0.17 "face" on the empty floor
        probe = IdleProbe(interval=2.0, min_conf=0.4, hits=2)
        self.assertFalse(any(probe.check(c, t * 2.0) for t, c in enumerate([0.13, 0.16, 0.17, 0.12, 0.15])))

    def test_clear_face_on_two_probes_in_a_row_wakes(self):
        probe = IdleProbe(interval=2.0, min_conf=0.4, hits=2)
        self.assertFalse(probe.check(0.9, 0.0))
        self.assertTrue(probe.check(0.85, 2.0))

    def test_a_miss_in_between_restarts_the_count(self):
        probe = IdleProbe(interval=2.0, min_conf=0.4, hits=2)
        self.assertFalse(probe.check(0.9, 0.0))
        self.assertFalse(probe.check(0.1, 2.0))
        self.assertFalse(probe.check(0.9, 4.0))
        self.assertTrue(probe.check(0.9, 6.0))

    def test_due_follows_the_interval(self):
        probe = IdleProbe(interval=2.0)
        self.assertTrue(probe.due(0.0))
        probe.check(0.0, 0.0)
        self.assertFalse(probe.due(1.9))
        self.assertTrue(probe.due(2.0))
        self.assertFalse(IdleProbe(interval=0).due(100.0))  # 0 = probe off

    def test_backoff_after_empty_episodes_and_reset_by_a_cat(self):
        probe = IdleProbe(interval=2.0, backoff_after=3, max_interval=30.0)
        intervals = []
        for _ in range(7):
            probe.episode_end(cat_seen=False)
            intervals.append(probe.current_interval)
        self.assertEqual(intervals, [2.0, 2.0, 4.0, 8.0, 16.0, 30.0, 30.0])
        probe.episode_end(cat_seen=True)
        self.assertEqual(probe.current_interval, 2.0)

    def test_backoff_off(self):
        probe = IdleProbe(interval=2.0, backoff_after=0)
        for _ in range(10):
            probe.episode_end(cat_seen=False)
        self.assertEqual(probe.current_interval, 2.0)


if __name__ == '__main__':
    unittest.main()
