"""Frame capture time.

Speeds must be computed from when a frame was *captured*, not from when the Pi
got round to reading it: inference, USB and queue delays vary between frames.
"""

import logging

log = logging.getLogger(__name__)

# Older than this (or in the future) means the timestamp can't be trusted
_MAX_AGE_S = 5.0
_warned = False


def capture_time(msg, now: float) -> float:
    """Capture time of a DepthAI message, in time.monotonic() seconds.

    DepthAI host-syncs timestamps to dai.Clock.now(), which on Linux is the
    same clock as time.monotonic().  Falls back to `now` (arrival time) if the
    message carries no usable timestamp.
    """
    global _warned
    ts = msg.getTimestamp().total_seconds()
    if -0.1 <= now - ts <= _MAX_AGE_S:
        return ts
    if not _warned:
        _warned = True
        log.warning(
            "%s timestamp unusable (%.3f, host clock %.3f) — using arrival time;"
            " speeds will be less accurate", type(msg).__name__, ts, now,
        )
    return now
