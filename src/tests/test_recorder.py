import json
import os
import tempfile
import time
import unittest

import numpy as np
from recorder import ClipRecorder, DropboxUploader, DropboxCleaner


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

    def test_full_dropbox_triggers_cleanup_then_retry(self):
        from recorder import InsufficientSpace
        up = FakeUploader()
        path = self._clip(up)
        runs, real_upload = [], up._upload

        def upload(p):
            if not runs:
                raise InsufficientSpace("Dropbox is full")
            real_upload(p)
        up._upload = upload
        up.cleaner.run = lambda **kw: runs.append(kw)
        self.assertTrue(up.upload_clip(path))
        self.assertEqual(runs, [{"force_space": True}])
        self.assertEqual(os.listdir(self.dir), [])

    def test_restart_requeues_finished_clips_and_drops_partial(self):
        path = self._clip(None)
        with open(os.path.join(self.dir, "20990101_000000.partial.mp4"), "wb") as f:
            f.write(b"x")
        up = FakeUploader()
        ClipRecorder(self.dir, uploader=up)
        self.assertEqual(up.queued, [path])
        self.assertFalse(any(".partial" in f for f in os.listdir(self.dir)))


DAY = 86400
MB = 1024 ** 2


def clip(base, days_old, size=MB, now=1_000_000_000):
    return {"base": base, "paths": [f"/catflap/{base}.json", f"/catflap/{base}.mp4"], "size": size,
            "time": now - days_old * DAY, "cat": base.rsplit("_", 1)[-1] in ("prey", "clean", "face")}


class TestCleanupPlan(unittest.TestCase):
    NOW = 1_000_000_000
    plan = staticmethod(DropboxCleaner.plan_deletions)

    def test_nothing_when_new_and_enough_space(self):
        clips = [clip("a_nocat", 1), clip("b_prey", 5)]
        self.assertEqual(self.plan(clips, self.NOW, 1000 * MB, 30, 300 * MB), [])

    def test_older_than_keep_days_deleted_even_cat_clips(self):
        clips = [clip("old_prey", 31), clip("old_nocat", 40), clip("new_nocat", 29)]
        names = [c["base"] for c in self.plan(clips, self.NOW, 1000 * MB, 30, 300 * MB)]
        self.assertEqual(sorted(names), ["old_nocat", "old_prey"])

    def test_low_space_deletes_oldest_nocat_before_cat(self):
        clips = [clip("c1_prey", 20), clip("n1_nocat", 10), clip("n2_nocat", 5), clip("c2_face", 1)]
        names = [c["base"] for c in self.plan(clips, self.NOW, 298 * MB, 30, 300 * MB)]
        self.assertEqual(names, ["n1_nocat", "n2_nocat"])  # cat clip from day 20 stays

    def test_cat_clips_only_when_no_nocat_left(self):
        clips = [clip("c1_prey", 20), clip("n1_nocat", 10), clip("c2_face", 1)]
        names = [c["base"] for c in self.plan(clips, self.NOW, 298 * MB, 30, 300 * MB)]
        self.assertEqual(names, ["n1_nocat", "c1_prey"])

    def test_age_deletions_count_towards_space(self):
        clips = [clip("old_nocat", 31, size=5 * MB), clip("new_nocat", 1)]
        names = [c["base"] for c in self.plan(clips, self.NOW, 296 * MB, 30, 300 * MB)]
        self.assertEqual(names, ["old_nocat"])

    def test_keep_days_zero_is_off(self):
        self.assertEqual(self.plan([clip("x_nocat", 999)], self.NOW, 1000 * MB, 0, 300 * MB), [])


class FakeResponse:
    def __init__(self, data, status=200):
        self.data, self.status_code, self.text = data, status, json.dumps(data)

    def json(self):
        return self.data

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)


class FakeDropbox:
    """Answers the Dropbox endpoints the cleaner uses; records the deleted paths."""

    def __init__(self, entries, free):
        self.entries, self.free, self.deleted, self.batches = entries, free, [], 0

    def post(self, url, data=None, headers=None, timeout=None):
        endpoint = url.split("/2/", 1)[1]
        body = json.loads(data) if data else None
        if endpoint == "users/get_space_usage":
            return FakeResponse({"allocation": {"allocated": 2000 * MB}, "used": 2000 * MB - self.free})
        if endpoint == "files/list_folder":
            return FakeResponse({"entries": self.entries[:3], "cursor": "c", "has_more": len(self.entries) > 3})
        if endpoint == "files/list_folder/continue":
            return FakeResponse({"entries": self.entries[3:], "has_more": False})
        if endpoint == "files/delete_batch":
            self.batches += 1
            self.deleted += [e["path"] for e in body["entries"]]
            return FakeResponse({".tag": "async_job_id", "async_job_id": "j"})
        if endpoint == "files/delete_batch/check":
            return FakeResponse({".tag": "complete", "entries": []})
        raise AssertionError(endpoint)


class TestCleanerRun(unittest.TestCase):
    def _cleaner(self, fake):
        up = DropboxUploader(os.path.join(tempfile.gettempdir(), "does_not_exist.env"))
        up.requests = fake
        up._access_token = lambda: "token"
        return up.cleaner

    @staticmethod
    def _entry(name, size=MB):
        return {".tag": "file", "name": name, "path_display": "/catflap/" + name, "size": size,
                "server_modified": "2026-12-01T00:00:00Z"}

    def test_deletes_old_clips_json_and_mp4_together(self):
        old = time.strftime("%Y%m%d_%H%M%S", time.localtime(time.time() - 40 * DAY))
        new = time.strftime("%Y%m%d_%H%M%S", time.localtime(time.time() - 2 * DAY))
        entries = [self._entry(f"{old}_nocat.json"), self._entry(f"{old}_nocat.mp4"),
                   self._entry(f"{new}_prey.json"), self._entry(f"{new}_prey.mp4"),
                   self._entry(f"{old}.partial.mp4"), {".tag": "folder", "name": "sub", "path_display": "/catflap/sub"}]
        fake = FakeDropbox(entries, free=1000 * MB)
        deleted = self._cleaner(fake).run()
        self.assertEqual(len(deleted), 2)
        self.assertEqual(sorted(fake.deleted), sorted(["/catflap/" + e["name"] for e in entries[:2] + entries[4:5]]))

    def test_dry_run_deletes_nothing(self):
        old = time.strftime("%Y%m%d_%H%M%S", time.localtime(time.time() - 40 * DAY))
        fake = FakeDropbox([self._entry(f"{old}_nocat.mp4")], free=1000 * MB)
        self.assertEqual(len(self._cleaner(fake).run(dry_run=True)), 1)
        self.assertEqual(fake.deleted, [])

    def test_large_deletion_is_chunked(self):
        old = time.localtime(time.time() - 40 * DAY)
        entries = [self._entry(time.strftime("%Y%m%d_%H%M", old) + f"{i % 60:02d}_n{i}_nocat.mp4") for i in range(1200)]
        fake = FakeDropbox(entries, free=1000 * MB)
        self._cleaner(fake).run()
        self.assertEqual(len(fake.deleted), 1200)
        self.assertEqual(fake.batches, 3)

    def test_error_is_caught(self):
        class Broken:
            def post(self, *a, **k):
                raise ConnectionError("offline")
        cleaner = self._cleaner(Broken())
        self.assertEqual(cleaner.run(), [])
        self.assertIn("error", cleaner.status)


if __name__ == '__main__':
    unittest.main()
