"""Lightweight two-sensor motion detector.

Two circular pixel-change sensors ('blobs') are placed at the calibration
reference points.  When one blob triggers, a timer starts.  If the other
blob triggers within the timeout window (derived from the minimum speed of
interest), a speed event is emitted based on the known inter-blob distance
and the elapsed time.

This runs entirely on the host CPU — no VPU inference required — so it is
essentially free in terms of compute.  It cannot classify vehicles, but it
is more reliable than tracking for vehicles that the neural network misses
(e.g. at night, with glare, or with unusual shapes).
"""

import math
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class _Blob:
    center: tuple       # (x, y) in pixels
    radius: int
    background: Optional[float] = None   # rolling mean brightness
    triggered_since: Optional[float] = None  # start of current trigger, or None


class BlobDetector:
    """Two-blob motion-based speed estimator.

    States
    ------
    IDLE       : neither blob has triggered
    WAITING_B  : blob A triggered first; waiting for blob B (vehicle going right)
    WAITING_A  : blob B triggered first; waiting for blob A (vehicle going left)
    CLEARING   : transit finished or discarded, but a vehicle may still cover a
                 blob; wait until both have been quiet for blob_rearm_s

    CLEARING matters because a typical car is longer than the A-B segment: it
    still covers the first blob when the second one fires.  Re-arming straight
    away would start a bogus transit in the opposite direction.
    """

    IDLE = "IDLE"
    WAITING_B = "WAITING_B"
    WAITING_A = "WAITING_A"
    CLEARING = "CLEARING"

    def __init__(self, cfg: dict) -> None:
        ref_a = cfg["calibration_ref_a"]   # [x, y]
        ref_b = cfg["calibration_ref_b"]
        self._distance_m: float = cfg["calibration_distance_m"]

        # Radius = half of (1/20th of segment length), minimum 5 px
        dx = ref_b[0] - ref_a[0]
        dy = ref_b[1] - ref_a[1]
        segment_px = math.sqrt(dx ** 2 + dy ** 2)
        default_radius = max(15, int(segment_px / 6))
        radius = cfg.get("blob_radius_px", default_radius)

        self._blob_a = _Blob(center=(int(ref_a[0]), int(ref_a[1])), radius=radius)
        self._blob_b = _Blob(center=(int(ref_b[0]), int(ref_b[1])), radius=radius)

        self._bg_alpha: float = cfg.get("blob_bg_alpha", 0.02)
        self._threshold: float = cfg.get("blob_change_threshold", 15.0)

        # Timeout = travel time at minimum speed of interest
        min_speed_kmh: float = cfg.get("blob_min_speed_kmh", 5.0)
        self._timeout_s: float = self._distance_m / (min_speed_kmh / 3.6)
        self._max_speed_kmh: float = cfg.get("blob_max_speed_kmh", 150.0)
        # Tighter cap for standalone blob events (no YOLO confirmation)
        self._standalone_max_kmh: float = cfg.get("blob_standalone_max_speed_kmh", 80.0)

        # Both blobs must be quiet this long before a new transit can start
        self._rearm_s: float = cfg.get("blob_rearm_s", 0.3)
        # A blob triggered non-stop for this long is a lighting change (or a
        # parked vehicle), not a transit: adopt the new brightness as background
        self._stuck_s: float = cfg.get("blob_stuck_s", 10.0)

        self._quiet_since: Optional[float] = None
        self._state: str = self.IDLE
        self._first_time: Optional[float] = None

    # ------------------------------------------------------------------
    def process(self, frame, now: Optional[float] = None) -> list:
        """Sample both blobs and update state machine.

        `now` should be the frame's capture time: elapsed time between the two
        blobs is what determines the speed.

        Returns a (possibly empty) list of dicts:
            direction  : "left" | "right"
            speed_kmh  : float
            source     : "blob"
        """
        if now is None:
            now = time.monotonic()

        trig_a = self._sample_and_update(self._blob_a, frame, now)
        trig_b = self._sample_and_update(self._blob_b, frame, now)

        events = []

        if self._state == self.IDLE:
            if trig_a and not trig_b:
                self._state = self.WAITING_B
                self._first_time = now
            elif trig_b and not trig_a:
                self._state = self.WAITING_A
                self._first_time = now
            elif trig_a and trig_b:
                # Direction unknown (lighting change, or too fast to resolve)
                self._finish(trig_a, trig_b)

        elif self._state == self.WAITING_B:
            if now - self._first_time > self._timeout_s:
                self._finish(trig_a, trig_b)      # timeout — discard
            elif trig_b:
                ev = self._make_event("right", now - self._first_time)
                if ev is not None:
                    events.append(ev)
                self._finish(trig_a, trig_b)

        elif self._state == self.WAITING_A:
            if now - self._first_time > self._timeout_s:
                self._finish(trig_a, trig_b)
            elif trig_a:
                ev = self._make_event("left", now - self._first_time)
                if ev is not None:
                    events.append(ev)
                self._finish(trig_a, trig_b)

        elif self._state == self.CLEARING:
            if trig_a or trig_b:
                self._quiet_since = None
            elif self._quiet_since is None:
                self._quiet_since = now
            elif now - self._quiet_since >= self._rearm_s:
                self._state = self.IDLE

        return events

    # ------------------------------------------------------------------
    @property
    def state(self) -> str:
        return self._state

    @property
    def blob_a(self) -> _Blob:
        return self._blob_a

    @property
    def blob_b(self) -> _Blob:
        return self._blob_b

    # ------------------------------------------------------------------
    def _finish(self, trig_a: bool, trig_b: bool) -> None:
        """End the current transit; re-arm only once both blobs are clear."""
        self._state = self.CLEARING if (trig_a or trig_b) else self.IDLE
        self._quiet_since = None

    def _sample_and_update(self, blob: _Blob, frame, now: float) -> bool:
        value = _mean_brightness(frame, blob.center, blob.radius)
        if blob.background is None:
            blob.background = value
            return False
        triggered = abs(value - blob.background) > self._threshold
        if not triggered:
            # Update background only when quiescent to avoid vehicle contamination
            blob.background += self._bg_alpha * (value - blob.background)
            blob.triggered_since = None
        elif blob.triggered_since is None:
            blob.triggered_since = now
        elif now - blob.triggered_since >= self._stuck_s:
            blob.background = value
            blob.triggered_since = None
            return False
        return triggered

    def _make_event(self, direction: str, elapsed_s: float) -> Optional[dict]:
        if elapsed_s < 0.01:
            return None
        speed_kmh = self._distance_m / elapsed_s * 3.6
        if speed_kmh > self._max_speed_kmh:
            return None
        return {
            "direction": direction,
            "speed_kmh": round(speed_kmh, 1),
            "source": "blob",
            "_blob_speed_kmh": round(speed_kmh, 1),  # preserved for cross-check
        }


# ---------------------------------------------------------------------------
def _mean_brightness(frame, center: tuple, radius: int) -> float:
    """Mean pixel brightness (averaged over BGR channels) inside a circle."""
    cx, cy = center
    r = radius
    y1 = max(0, cy - r)
    y2 = min(frame.shape[0], cy + r + 1)
    x1 = max(0, cx - r)
    x2 = min(frame.shape[1], cx + r + 1)
    roi = frame[y1:y2, x1:x2]          # (h, w, 3)
    if roi.size == 0:
        return 0.0
    brightness = roi.mean(axis=2)       # (h, w) — mean over BGR
    lcy, lcx = cy - y1, cx - x1
    ys, xs = np.ogrid[:brightness.shape[0], :brightness.shape[1]]
    mask = (xs - lcx) ** 2 + (ys - lcy) ** 2 <= r ** 2
    return float(brightness[mask].mean()) if mask.any() else float(brightness.mean())
