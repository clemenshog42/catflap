"""Thermal guard for the Pi server: when the Pi gets too hot, open the flap and pause the detection.

Opening is the safe side for the cats (nobody is locked out while the flap cannot decide); pausing the
pipeline takes almost all load off the CPU so the Pi can cool down. Detection only resumes after the
temperature fell clearly below the trip point AND a minimum pause has passed (hysteresis), so the flap
does not switch back and forth around the limit.
"""


class ThermalGuard:
    def __init__(self, pause_at=80.0, resume_at=70.0, min_pause=300.0):
        if resume_at >= pause_at:
            raise ValueError("resume_at must be below pause_at")
        self.pause_at = pause_at
        self.resume_at = resume_at
        self.min_pause = min_pause
        self.paused = False
        self.since = None
        self.reason = ""
        self.peak = None

    def update(self, temp, throttled_now, now):
        """One reading: temperature in °C (None if unknown) and the active throttling reasons (list, may be None).
        Returns 'pause', 'resume' or None (no change)."""
        if not self.paused:
            hot = temp is not None and temp >= self.pause_at
            limiting = bool(throttled_now) and any(r != "under-voltage" for r in throttled_now)
            if hot or limiting:
                self.paused = True
                self.since = now
                self.peak = temp
                if hot:
                    self.reason = f"{temp:.1f} °C, limit {self.pause_at:.0f} °C"
                else:
                    self.reason = "Pi is limiting itself: " + ", ".join(throttled_now)
                return "pause"
            return None
        if temp is not None:
            self.peak = temp if self.peak is None else max(self.peak, temp)
        if temp is not None and temp <= self.resume_at and now - self.since >= self.min_pause:
            self.paused = False
            self.reason = f"cooled down to {temp:.1f} °C"
            return "resume"
        return None

    def status(self):
        return {"paused": self.paused, "since": self.since, "reason": self.reason, "peak_c": self.peak,
                "pause_at": self.pause_at, "resume_at": self.resume_at}
