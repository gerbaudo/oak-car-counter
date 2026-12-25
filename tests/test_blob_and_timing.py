"""Simulated-traffic tests; no camera or model needed.

Run from the project root:
    python -m unittest discover tests
"""

import sys
import unittest
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from blob_detector import BlobDetector  # noqa: E402
from timing import capture_time  # noqa: E402

PX_PER_M = 37.5
A_X, B_X = 251, 401
CFG = {
    "calibration_ref_a": [A_X, 374],
    "calibration_ref_b": [B_X, 374],
    "calibration_distance_m": 4.0,
    "blob_change_threshold": 50.0,
}


def car(t0, kmh=40, length_m=4.5, direction="right"):
    """A car whose front reaches its first sensor at t0."""
    return t0, kmh, length_m, direction


def render(cars, t, background):
    frame = np.full((640, 640, 3), background, np.uint8)
    for t0, kmh, length_m, direction in cars:
        travelled = (t - t0) * kmh / 3.6 * PX_PER_M
        length = length_m * PX_PER_M
        if direction == "right":
            x1, x2 = A_X + travelled - length, A_X + travelled
        else:
            x1, x2 = B_X - travelled, B_X - travelled + length
        x1, x2 = int(np.clip(x1, 0, 640)), int(np.clip(x2, 0, 640))
        frame[320:430, x1:x2] = 230
    return frame


def simulate(cars, fps=15, duration=12.0, background=lambda t: 100):
    detector = BlobDetector(CFG)
    events = []
    for i in range(int(duration * fps)):
        t = i / fps
        events += detector.process(render(cars, t, background(t)), t)
    return events


class BlobDetectorTest(unittest.TestCase):
    def assert_transits(self, events, directions, kmh=40, tolerance=0.2):
        self.assertEqual([e["direction"] for e in events], directions)
        for e in events:
            self.assertAlmostEqual(e["speed_kmh"], kmh, delta=kmh * tolerance)

    def test_single_car_each_direction(self):
        for direction in ("right", "left"):
            with self.subTest(direction):
                self.assert_transits(
                    simulate([car(3, direction=direction)]), [direction])

    def test_following_car_creates_no_phantom(self):
        for direction in ("right", "left"):
            for gap in (1.5, 2.0, 2.5, 3.0, 4.0):
                with self.subTest(direction=direction, gap=gap):
                    cars = [car(3, direction=direction),
                            car(3 + gap, direction=direction)]
                    self.assert_transits(simulate(cars), [direction] * 2)

    def test_long_vehicle_counted_once(self):
        self.assert_transits(simulate([car(3, length_m=16)]), ["right"])

    def test_recovers_from_lasting_brightness_step(self):
        for level in (20, 160):
            with self.subTest(level):
                events = simulate([car(16)], duration=20,
                                  background=lambda t: 100 if t < 2 else level)
                self.assert_transits(events, ["right"])


class CaptureTimeTest(unittest.TestCase):
    @staticmethod
    def msg(seconds):
        return SimpleNamespace(getTimestamp=lambda: timedelta(seconds=seconds))

    def test_uses_capture_time(self):
        self.assertAlmostEqual(capture_time(self.msg(99.88), 100.0), 99.88)

    def test_falls_back_when_unusable(self):
        for bad in (0.0, 200.0):
            with self.subTest(bad):
                self.assertEqual(capture_time(self.msg(bad), 100.0), 100.0)


if __name__ == "__main__":
    unittest.main()
