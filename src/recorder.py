"""Records one video clip per detection episode on the Pi (for later analysis) and uploads it to Dropbox.

A clip starts when the motion gate switches to active and ends when it goes idle again. It contains the raw
camera frames (no overlays), so the clips can be run through the pipeline/evaluation again later. Next to each
clip, a .json file holds the decision and the events of the episode.

On the Pi the folder is in RAM (/dev/shm), so the USB stick is not worn by video writes: a clip only lives
there until the DropboxUploader has uploaded it, then it is deleted. The oldest clips are dropped when the
folder grows above max_bytes (e.g. while Dropbox is unreachable).
"""
import calendar
import json
import os
import queue
import threading
import time

import cv2

CLIP_FPS = 5.0  # roughly the detection rate on the Pi; only affects playback speed
CAT_DECISIONS = ("prey", "clean", "face")  # clips with a cat; kept longer than nocat clips when Dropbox is full


def human_size(n):
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit in ("B", "KB") else f"{n:.1f} {unit}"
        n /= 1024


class ClipRecorder:
    def __init__(self, directory, max_bytes=5 * 1024 ** 3, max_seconds=300, uploader=None):
        self.directory = directory
        self.max_bytes = max_bytes
        self.max_frames = int(max_seconds * CLIP_FPS)  # safety cap for very long episodes
        self.uploader = uploader
        self.writer = None
        self.base = None
        self.frames = 0
        self.started = None
        self.meta = {}
        os.makedirs(directory, exist_ok=True)
        self._resume()

    def _resume(self):
        """After a service restart (RAM folder still there): drop half-written clips, re-queue finished ones."""
        for fn in os.listdir(self.directory):
            if ".partial" in fn:
                self._remove(os.path.join(self.directory, fn))
        if self.uploader is not None:
            for fn, *_ in sorted(self.clips(), key=lambda c: c[3]):
                self.uploader.enqueue_clip(os.path.join(self.directory, fn))

    @staticmethod
    def _remove(path):
        try:
            os.remove(path)
        except OSError:
            pass

    @property
    def recording(self):
        return self.writer is not None

    def start(self, reason=""):
        if self.recording:
            return
        self.started = time.time()
        self.base = time.strftime("%Y%m%d_%H%M%S", time.localtime(self.started))
        self.frames = 0
        self.meta = {"start": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(self.started)),
                     "reason": reason, "events": [], "decisions": []}
        # The writer is opened with the first frame (frame size known then)

    def add(self, frame):
        if self.base is None or self.frames >= self.max_frames:
            return
        if frame.ndim == 3 and frame.shape[2] == 4:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
        if self.writer is None:
            h, w = frame.shape[:2]
            path = os.path.join(self.directory, self.base + ".partial.mp4")
            self.writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), CLIP_FPS, (w, h))
        self.writer.write(frame)
        self.frames += 1

    def face(self, conf, min_conf):
        """Highest face confidence of one processed frame (training analysis: do the cats show their face?)."""
        if self.base is not None:
            self.meta["max_face_conf"] = round(max(self.meta.get("max_face_conf", 0.0), conf), 3)
            if conf >= min_conf:
                self.meta["face_frames"] = self.meta.get("face_frames", 0) + 1

    def note(self, text):
        """Event during the episode (decision, flap movement, ...)."""
        if self.base is not None:
            self.meta["events"].append({"t": round(time.time() - self.started, 1), "text": text})
            lower = text.lower()
            if "prey" in lower:
                self.meta["decisions"].append("prey")
            elif "clean" in lower:
                self.meta["decisions"].append("clean")
            elif "training" in lower and "unlocking" in lower:
                self.meta["decisions"].append("face")  # training mode opened the flap for a shown face

    def stop(self):
        """Closes the clip; returns the final video path or None."""
        if self.base is None:
            return None
        base, writer = self.base, self.writer
        self.base, self.writer = None, None
        if writer is None:
            return None
        writer.release()
        decisions = self.meta["decisions"]
        decision = next((d for d in ("prey", "clean", "face") if d in decisions), "nocat")
        self.meta.setdefault("face_frames", 0)
        self.meta.setdefault("max_face_conf", 0.0)
        self.meta.update({"decision": decision, "frames": self.frames,
                          "duration_s": round(time.time() - self.started, 1), "fps": CLIP_FPS})
        name = f"{base}_{decision}"
        final = os.path.join(self.directory, name + ".mp4")
        os.replace(os.path.join(self.directory, base + ".partial.mp4"), final)
        with open(os.path.join(self.directory, name + ".json"), "w") as f:
            json.dump(self.meta, f, indent=1)
        self.enforce_limit()
        if self.uploader is not None:
            self.uploader.enqueue_clip(final)
        return final

    def clips(self):
        """Finished clips, newest first: list of (name, size, decision, mtime)."""
        out = []
        for fn in os.listdir(self.directory):
            if fn.endswith(".mp4") and ".partial" not in fn:
                p = os.path.join(self.directory, fn)
                decision = fn[:-4].rsplit("_", 1)[-1]
                try:
                    out.append((fn, os.path.getsize(p), decision, os.path.getmtime(p)))
                except OSError:
                    pass  # just uploaded and deleted by the uploader thread
        return sorted(out, key=lambda c: c[3], reverse=True)

    def total_bytes(self):
        total = 0
        for f in os.listdir(self.directory):
            try:
                total += os.path.getsize(os.path.join(self.directory, f))
            except OSError:
                pass
        return total

    def enforce_limit(self):
        """Deletes the oldest clips (and their .json) until the folder fits into max_bytes."""
        clips = sorted(self.clips(), key=lambda c: c[3])
        total = self.total_bytes()
        while total > self.max_bytes and len(clips) > 1:
            fn = clips.pop(0)[0]
            for f in (fn, fn[:-4] + ".json"):
                p = os.path.join(self.directory, f)
                try:
                    total -= os.path.getsize(p)
                    os.remove(p)
                except OSError:
                    pass


class DropboxUploader:
    """Uploads finished clips in a background thread (Dropbox HTTP API, no extra package).

    Configured by a file with three lines KEY=value (default ~/catflap/dropbox.env, not in git):
        DROPBOX_APP_KEY=...
        DROPBOX_APP_SECRET=...
        DROPBOX_REFRESH_TOKEN=...
    Files go to /<folder>/<file name> inside the app folder.
    A clip is uploaded as a unit (.json first, then .mp4); with delete_after both local files are deleted once
    both are in Dropbox. A clip whose upload keeps failing goes back to the end of the queue, so it is retried
    until it is uploaded or dropped by the recorder's size limit.
    """

    RETRIES = 5

    def __init__(self, env_file, folder="/catflap", delete_after=True, retry_wait=30,
                 keep_days=30, min_free_bytes=300 * 1024 ** 2, cleanup_interval=6 * 3600):
        import requests  # installed with ultralytics
        self.requests = requests
        self.folder = folder.rstrip("/")
        self.cfg = self._read_env(env_file)
        self.enabled = all(k in self.cfg for k in ("DROPBOX_APP_KEY", "DROPBOX_APP_SECRET", "DROPBOX_REFRESH_TOKEN"))
        self.status = "not configured" if not self.enabled else "ready"
        self.delete_after = delete_after
        self.retry_wait = retry_wait
        self.token, self.token_expires = None, 0
        self.q = queue.Queue()
        self.cleaner = DropboxCleaner(self, keep_days, min_free_bytes, cleanup_interval)
        if self.enabled:
            threading.Thread(target=self._run, daemon=True).start()

    @staticmethod
    def _read_env(path):
        cfg = {}
        try:
            with open(path) as f:
                for line in f:
                    if "=" in line and not line.strip().startswith("#"):
                        k, v = line.strip().split("=", 1)
                        cfg[k.strip()] = v.strip()
        except OSError:
            pass
        return cfg

    def enqueue_clip(self, mp4_path):
        if self.enabled:
            self.q.put(mp4_path)

    @property
    def pending(self):
        return self.q.qsize()

    def _access_token(self):
        if self.token and time.time() < self.token_expires - 60:
            return self.token
        r = self.requests.post("https://api.dropboxapi.com/oauth2/token", timeout=30, data={
            "grant_type": "refresh_token", "refresh_token": self.cfg["DROPBOX_REFRESH_TOKEN"],
            "client_id": self.cfg["DROPBOX_APP_KEY"], "client_secret": self.cfg["DROPBOX_APP_SECRET"]})
        r.raise_for_status()
        data = r.json()
        self.token, self.token_expires = data["access_token"], time.time() + data.get("expires_in", 14400)
        return self.token

    def _upload(self, path):
        with open(path, "rb") as f:
            body = f.read()
        r = self.requests.post("https://content.dropboxapi.com/2/files/upload", timeout=300, data=body, headers={
            "Authorization": f"Bearer {self._access_token()}",
            "Content-Type": "application/octet-stream",
            "Dropbox-API-Arg": json.dumps({"path": f"{self.folder}/{os.path.basename(path)}", "mode": "overwrite"})})
        if r.status_code == 409 and "insufficient_space" in r.text:
            raise InsufficientSpace("Dropbox is full")
        r.raise_for_status()

    def upload_clip(self, mp4_path):
        """Uploads the clip's .json and .mp4; True when done (or nothing left to upload), False after RETRIES
        failed attempts. Files deleted by the size limit in the meantime are skipped."""
        files = [mp4_path[:-4] + ".json", mp4_path]
        done = set()
        for attempt in range(self.RETRIES):
            try:
                for path in files:
                    if path not in done and os.path.exists(path):
                        self._upload(path)
                        done.add(path)
                break
            except InsufficientSpace as e:
                print(f"[Dropbox] Upload of {os.path.basename(mp4_path)} failed: {e}, cleaning up")
                self.status = "Dropbox full, cleaning up"
                self.cleaner.run(force_space=True)
            except Exception as e:
                self.status = f"error ({type(e).__name__}), retrying"
                print(f"[Dropbox] Upload of {os.path.basename(mp4_path)} failed: {e}")
                time.sleep(self.retry_wait * (attempt + 1))
        else:
            return False
        if done:
            self.status = f"last upload {time.strftime('%H:%M')}"
            print(f"[Dropbox] Uploaded {os.path.basename(mp4_path)}")
        if self.delete_after:
            for path in files:
                try:
                    os.remove(path)
                except OSError:
                    pass
        return True

    def process_next(self, timeout=None):
        """Takes one clip from the queue and uploads it; a failed clip goes back to the end of the queue.
        Returns without doing anything when no clip arrives within timeout seconds."""
        try:
            path = self.q.get(timeout=timeout)
        except queue.Empty:
            return
        if not os.path.exists(path):
            return  # dropped by the size limit in the meantime
        if not self.upload_clip(path):
            self.q.put(path)  # keep it (in RAM) and try again after the others

    def _run(self):
        while True:
            if self.cleaner.due(time.time()):
                self.cleaner.run()
            self.process_next(timeout=60)


class InsufficientSpace(Exception):
    pass


class DropboxCleaner:
    """Keeps the Dropbox folder from filling up (runs in the uploader thread).

    1. Every clip (.mp4 + .json) older than keep_days is deleted.
    2. While the account has less than min_free_bytes free: the oldest nocat clips are deleted first; clips with
       a cat (prey / clean / face) only when no nocat clip is left.
    Only files inside the uploader's folder are ever listed or deleted.
    """

    BATCH = 500  # paths per files/delete_batch call

    def __init__(self, api, keep_days=30, min_free_bytes=300 * 1024 ** 2, interval=6 * 3600):
        self.api = api  # DropboxUploader: token, requests, folder
        self.keep_days = keep_days
        self.min_free_bytes = min_free_bytes
        self.interval = interval
        self.last_run = float("-inf")
        self.free_bytes = None
        self.status = "not run yet"

    def due(self, now):
        return now - self.last_run >= self.interval

    def _post(self, endpoint, payload):
        r = self.api.requests.post(f"https://api.dropboxapi.com/2/{endpoint}", timeout=60, data=json.dumps(payload),
                                   headers={"Authorization": f"Bearer {self.api._access_token()}",
                                            "Content-Type": "application/json"})
        r.raise_for_status()
        return r.json()

    def space(self):
        """Free bytes in the account."""
        usage = self._post("users/get_space_usage", None)
        return usage["allocation"]["allocated"] - usage["used"]

    @staticmethod
    def clip_time(base, server_modified=None):
        try:
            return time.mktime(time.strptime(base[:15], "%Y%m%d_%H%M%S"))
        except ValueError:
            if server_modified:
                return calendar.timegm(time.strptime(server_modified, "%Y-%m-%dT%H:%M:%SZ"))
            return time.time()  # unknown: treated as new

    def list_clips(self):
        """Clips in the folder: list of dicts with base, paths, size, time, cat."""
        res = self._post("files/list_folder", {"path": self.api.folder, "limit": 2000})
        entries = res["entries"]
        while res.get("has_more"):
            res = self._post("files/list_folder/continue", {"cursor": res["cursor"]})
            entries += res["entries"]
        clips = {}
        for e in entries:
            if e.get(".tag") != "file":
                continue
            base = e["name"].rsplit(".", 1)[0]
            if base.endswith(".partial"):
                base = base[:-8] + "_partial"  # half-written leftover: counts as nocat
            c = clips.setdefault(base, {"base": base, "paths": [], "size": 0,
                                        "time": self.clip_time(base, e.get("server_modified")),
                                        "cat": base.rsplit("_", 1)[-1] in CAT_DECISIONS})
            c["paths"].append(e["path_display"])
            c["size"] += e.get("size", 0)
        return list(clips.values())

    @staticmethod
    def plan_deletions(clips, now, free_bytes, keep_days, min_free_bytes):
        """Clips to delete: all older than keep_days (0 = no age limit), then oldest nocat before oldest cat
        clips until min_free_bytes would be free."""
        old = [c for c in clips if keep_days > 0 and now - c["time"] > keep_days * 86400]
        delete = list(old)
        free = free_bytes + sum(c["size"] for c in old)
        for c in sorted((c for c in clips if c not in old), key=lambda c: (c["cat"], c["time"])):
            if free >= min_free_bytes:
                break
            delete.append(c)
            free += c["size"]
        return delete

    def delete(self, paths):
        for i in range(0, len(paths), self.BATCH):
            chunk = paths[i:i + self.BATCH]
            res = self._post("files/delete_batch", {"entries": [{"path": p} for p in chunk]})
            job = res.get("async_job_id")
            for _ in range(120):  # batches run as a job; wait up to ~2 min for it
                if res.get(".tag") not in ("async_job_id", "in_progress"):
                    break
                time.sleep(1)
                res = self._post("files/delete_batch/check", {"async_job_id": job})
            if res.get(".tag") == "failed":
                raise RuntimeError(f"delete_batch failed: {res}")

    def run(self, dry_run=False, force_space=False):
        """One cleanup; returns the clips (to be) deleted. Errors are logged and retried at the next run.
        force_space: the account is full (upload refused), free space as reported may lag behind."""
        self.last_run = time.time()
        try:
            free = self.space()
            if force_space:
                free = min(free, 0)
            clips = self.list_clips()
            delete = self.plan_deletions(clips, time.time(), free, self.keep_days, self.min_free_bytes)
            freed = sum(c["size"] for c in delete)
            if delete and not dry_run:
                self.delete([p for c in delete for p in c["paths"]])
            self.free_bytes = free + (0 if dry_run else freed)
            self.status = (f"{'would delete' if dry_run else 'deleted'} {len(delete)} clips "
                           f"({human_size(freed)}) at {time.strftime('%H:%M')}")
            print(f"[Dropbox] Cleanup: {self.status}, {len(clips)} clips in {self.api.folder}, "
                  f"free {human_size(self.free_bytes)}")
            return delete
        except Exception as e:
            self.status = f"cleanup error ({type(e).__name__})"
            print(f"[Dropbox] Cleanup failed: {e}")
            return []
