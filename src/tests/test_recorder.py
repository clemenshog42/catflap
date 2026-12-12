import json
import os
import tempfile
import unittest

import numpy as np
from recorder import ClipRecorder, DropboxUploader


def frame(v=0, channels=3):
    return np.full((480, 640, channels), v, dtype=np.uint8)


class TestClipRecorder(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def test_clip_with_prey_decision(self):
        rec = ClipRecorder(self.dir)
        rec.start("changed pixels 3.0%")
        for i in range(10):
            rec.add(frame(i * 20, channels=4))  # camera frames have 4 channels
        rec.note("Clean cat detected, unlocking for 30 s")
        rec.note("Cat WITH PREY detected, locking")
        path = rec.stop()
        self.assertTrue(path.endswith("_prey.mp4"))
        self.assertGreater(os.path.getsize(path), 0)
        with open(path[:-4] + ".json") as f:
            meta = json.load(f)
        self.assertEqual(meta["frames"], 10)
        self.assertEqual(meta["decision"], "prey")
        self.assertEqual(len(meta["events"]), 2)
        self.assertEqual(rec.clips()[0][2], "prey")

    def test_face_statistics(self):
        rec = ClipRecorder(self.dir)
        rec.start()
        rec.add(frame())
        for conf in (0.0, 0.1, 0.4, 0.8):
            rec.face(conf, min_conf=0.25)
        with open(rec.stop()[:-4] + ".json") as f:
            meta = json.load(f)
        self.assertEqual(meta["face_frames"], 2)
        self.assertEqual(meta["max_face_conf"], 0.8)

    def test_episode_without_cat(self):
        rec = ClipRecorder(self.dir)
        rec.start()
        rec.add(frame())
        self.assertTrue(rec.stop().endswith("_nocat.mp4"))

    def test_training_unlock_is_labelled_face(self):
        rec = ClipRecorder(self.dir)
        rec.start("cat seen by idle probe")
        rec.add(frame())
        rec.note("Training: cat face seen 3x, unlocking for 30 s")
        rec.note("Auto-lock after 30 s")
        path = rec.stop()
        self.assertTrue(path.endswith("_face.mp4"))
        self.assertEqual(rec.clips()[0][2], "face")

    def test_clean_decision_beats_face(self):
        rec = ClipRecorder(self.dir)
        rec.start()
        rec.add(frame())
        rec.note("Training: cat face seen 3x, unlocking for 30 s")
        rec.note("Detected clean cat (flap not moved, mode train)")
        self.assertTrue(rec.stop().endswith("_clean.mp4"))

    def test_stop_without_frames_writes_nothing(self):
        rec = ClipRecorder(self.dir)
        rec.start()
        self.assertIsNone(rec.stop())
        self.assertEqual(os.listdir(self.dir), [])

    def test_size_limit_deletes_oldest(self):
        rec = ClipRecorder(self.dir)
        for name in ("20260101_000000_nocat", "20260101_000100_nocat", "20260101_000200_clean"):
            with open(os.path.join(self.dir, name + ".mp4"), "wb") as f:
                f.write(b"x" * 1000)
            with open(os.path.join(self.dir, name + ".json"), "w") as f:
                f.write("{}")
        for i, (fn, *_rest) in enumerate(sorted(rec.clips(), key=lambda c: c[0])):
            os.utime(os.path.join(self.dir, fn), (i, i))  # file names are in time order
        rec.max_bytes = 2100
        rec.enforce_limit()
        names = sorted(os.listdir(self.dir))
        self.assertNotIn("20260101_000000_nocat.mp4", names)
        self.assertNotIn("20260101_000000_nocat.json", names)
        self.assertIn("20260101_000200_clean.mp4", names)


class FakeUploader(DropboxUploader):
    """Uploader without network or thread: records uploads, can be made to fail."""

    def __init__(self, fail=False):
        super().__init__(os.path.join(tempfile.gettempdir(), "does_not_exist.env"), retry_wait=0)
        self.enabled = True
        self.fail = fail
        self.uploaded = []
        self.queued = []

    def enqueue_clip(self, mp4_path):
        self.queued.append(mp4_path)

    def _upload(self, path):
        if self.fail:
            raise ConnectionError("offline")
        with open(path, "rb") as f:
            f.read()
        self.uploaded.append(os.path.basename(path))


class TestDropboxUploader(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def _clip(self, up):
        rec = ClipRecorder(self.dir, uploader=up)
        rec.start()
        rec.add(frame())
        return rec.stop()

    def test_disabled_without_config(self):
        up = DropboxUploader(os.path.join(tempfile.gettempdir(), "does_not_exist.env"))
        self.assertFalse(up.enabled)
        self.assertEqual(up.status, "not configured")
        up.enqueue_clip("anything.mp4")  # ignored, no error

    def test_clip_deleted_after_upload_json_first(self):
        up = FakeUploader()
        path = self._clip(up)
        self.assertEqual(up.queued, [path])
        self.assertTrue(up.upload_clip(path))
        name = os.path.basename(path)[:-4]
        self.assertEqual(up.uploaded, [name + ".json", name + ".mp4"])
        self.assertEqual(os.listdir(self.dir), [])

    def test_failed_upload_keeps_clip(self):
        up = FakeUploader(fail=True)
        path = self._clip(up)
        self.assertFalse(up.upload_clip(path))
        self.assertTrue(os.path.exists(path))
        self.assertTrue(os.path.exists(path[:-4] + ".json"))

    def test_failed_clip_goes_back_to_queue(self):
        up = FakeUploader(fail=True)
        path = self._clip(up)
        other = os.path.join(self.dir, "later_nocat.mp4")
        open(other, "wb").close()
        up.q.put(path)
        up.q.put(other)
        up.process_next()
        self.assertEqual(list(up.q.queue), [other, path])  # failed clip retried after the others
        self.assertTrue(os.path.exists(path))

    def test_clip_dropped_by_size_limit_is_skipped(self):
        up = FakeUploader()
        up.q.put(os.path.join(self.dir, "gone_nocat.mp4"))
        up.process_next()
        self.assertEqual(up.uploaded, [])
        self.assertEqual(up.pending, 0)

    def test_restart_requeues_finished_clips_and_drops_partial(self):
        path = self._clip(None)
        with open(os.path.join(self.dir, "20990101_000000.partial.mp4"), "wb") as f:
            f.write(b"x")
        up = FakeUploader()
        ClipRecorder(self.dir, uploader=up)
        self.assertEqual(up.queued, [path])
        self.assertFalse(any(".partial" in f for f in os.listdir(self.dir)))


if __name__ == '__main__':
    unittest.main()
