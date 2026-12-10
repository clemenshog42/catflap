"""Training mode: the flap opens once the camera has seen a cat face a few times, prey or not.

Looking at the camera becomes the key to the flap, so the cats learn to show their face, which the
prey detection needs later. Counts raw detector boxes (not tracker IDs), because short glimpses of a face
are exactly what the tracker cannot confirm.
"""
from collections import deque


class FaceTrainer:
    def __init__(self, required=3, window=10.0, min_conf=0.25):
        self.required = required
        self.window = window
        self.min_conf = min_conf
        self.sightings = deque()

    @property
    def count(self):
        return len(self.sightings)

    def _expire(self, now):
        while self.sightings and now - self.sightings[0] > self.window:
            self.sightings.popleft()

    def update(self, max_conf, now):
        """One processed frame with its highest face confidence. True once enough faces were seen."""
        self._expire(now)
        if max_conf >= self.min_conf:
            self.sightings.append(now)
        return len(self.sightings) >= self.required

    def reset(self):
        self.sightings.clear()
