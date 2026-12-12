"""Cheap motion gate for the Raspberry Pi server.

While nothing moves in front of the flap, the expensive cat/prey pipeline is not run; only this frame
difference check (well under 1 ms per frame) watches the scene. Not used by the offline evaluation.
"""
import cv2
import numpy as np


class MotionDetector:
    """Frame difference against a slowly adapting background on a small, blurred greyscale image.

    min_area:     share of the image (0..1) the LARGEST connected changed area must cover. Small things such as
                  a leaf form small areas; a cat forms one large area (the mask is dilated first so a uniform
                  coat that only changes at its edges still counts as one area).
    persist:      number of consecutive checks that must show such an area (2 = 0.4 s while idle at 5 Hz),
                  so something blowing through for a single frame does not wake the pipeline.
    light_change: if at least this share of the image changes at once while nothing was moving before, it is
                  a light/exposure change (sun, IR), not an animal: the background is reset instead (0 = off).
    alpha:        adaptation rate of the background; slow light changes are absorbed.
    """

    def __init__(self, min_area=0.015, persist=2, light_change=0.6, pixel_threshold=25, alpha=0.05, size=(160, 120)):
        self.min_area = min_area
        self.persist = persist
        self.light_change = light_change
        self.pixel_threshold = pixel_threshold
        self.alpha = alpha
        self.size = size
        self.background = None
        self.streak = 0
        self.last_ratio = 0.0
        self.last_blob = 0.0
        self.light_resets = 0
        self.kernel = np.ones((5, 5), np.uint8)

    def _prepare(self, frame):
        small = cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA)
        if small.ndim == 3:
            gray = cv2.cvtColor(small, cv2.COLOR_BGRA2GRAY if small.shape[2] == 4 else cv2.COLOR_BGR2GRAY)
        else:
            gray = small
        return cv2.GaussianBlur(gray, (5, 5), 0)

    def has_motion(self, frame):
        return self._step(self._prepare(frame))

    def has_motion_gray(self, gray):
        """Same check on a greyscale image, e.g. the Y plane of the camera's small lores stream
        (already grey and usually already at `size`, so no colour conversion and no resize of the big frame)."""
        if gray.shape[:2] != (self.size[1], self.size[0]):
            gray = cv2.resize(gray, self.size, interpolation=cv2.INTER_AREA)
        return self._step(cv2.GaussianBlur(gray, (5, 5), 0))

    def _step(self, gray):
        if self.background is None:
            self.background = gray.astype("float32")
            self.last_ratio = 0.0
            return False
        diff = cv2.absdiff(gray, cv2.convertScaleAbs(self.background))
        _, mask = cv2.threshold(diff, self.pixel_threshold, 255, cv2.THRESH_BINARY)
        self.last_ratio = cv2.countNonZero(mask) / mask.size
        if self.light_change and self.streak == 0 and self.last_ratio >= self.light_change:
            # Whole image changed at once out of a still scene: light, not an animal
            self.background = gray.astype("float32")
            self.last_blob = 0.0
            self.light_resets += 1
            return False
        mask = cv2.dilate(mask, self.kernel)
        n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        self.last_blob = stats[1:, cv2.CC_STAT_AREA].max() / mask.size if n > 1 else 0.0
        cv2.accumulateWeighted(gray, self.background, self.alpha)
        self.streak = self.streak + 1 if self.last_blob >= self.min_area else 0
        return self.streak >= self.persist


class IdleProbe:
    """While idle, one full detection every `interval` seconds finds cats that sit still (no motion).

    A probe only wakes the pipeline if the face confidence is at least min_conf on `hits` probes in a row:
    the detector runs at conf 0.1, and on an empty scene it often reports a weak "face" (0.12-0.17), which
    used to wake the Pi every few seconds all day long.
    Back-off: after `backoff_after` episodes in a row without a cat, the interval doubles with every further
    such episode (up to max_interval); one episode with a cat resets it.
    """

    def __init__(self, interval=2.0, min_conf=0.3, hits=1, backoff_after=3, max_interval=10.0):
        self.interval = interval
        self.min_conf = min_conf
        self.hits = max(1, hits)
        self.backoff_after = backoff_after
        self.max_interval = max(interval, max_interval)
        self.last = float("-inf")
        self.streak = 0
        self.empty_episodes = 0

    @property
    def current_interval(self):
        extra = self.empty_episodes - self.backoff_after + 1
        if self.backoff_after <= 0 or extra <= 0:
            return self.interval
        return min(self.max_interval, self.interval * 2 ** extra)

    def due(self, now):
        return self.interval > 0 and now - self.last >= self.current_interval

    def check(self, max_conf, now):
        """Result of one probe (highest face confidence). True = wake the pipeline."""
        self.last = now
        self.streak = self.streak + 1 if max_conf >= self.min_conf else 0
        if self.streak >= self.hits:
            self.streak = 0
            return True
        return False

    def episode_end(self, cat_seen):
        """An active episode ended; cat_seen = a cat face (>= min_conf) or a decision occurred in it."""
        self.empty_episodes = 0 if cat_seen else self.empty_episodes + 1
        self.streak = 0


class MotionGate:
    """Decides whether the detection pipeline runs.

    idle -> active: as soon as motion is seen.
    active -> idle: only when the state machine tracks no cat any more AND there was no motion for idle_after
                    seconds, so a running decision (or a prey lock) is never cut short.
    """

    IDLE = "idle"
    ACTIVE = "active"

    def __init__(self, idle_after=5.0):
        self.idle_after = idle_after
        self.mode = self.IDLE
        self.last_motion = float("-inf")

    def step(self, motion, has_tracks, now):
        """Returns (mode, changed)."""
        previous = self.mode
        if motion:
            self.last_motion = now
            self.mode = self.ACTIVE
        elif self.mode == self.ACTIVE and not has_tracks and now - self.last_motion >= self.idle_after:
            self.mode = self.IDLE
        return self.mode, self.mode != previous
