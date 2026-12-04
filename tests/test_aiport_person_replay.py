import csv
from collections import defaultdict
from io import BytesIO
from pathlib import Path

import pytest
from PIL import Image

from keystone.aiport_detector import Detection, SmartDetectTracker, SnapshotRingBuffer


@pytest.mark.parametrize(("reentry_ms", "visits"), [(0, 3), (25_000, 1)])
def test_replay_person_pausing_and_returning_at_frame_edges(reentry_ms, visits):
    # Motion-gated YOLOX-M person boxes sampled at 2 fps from the recording in #146, starting at the
    # first enter. The walker pauses in view, then exits and returns through two frame edges.
    # Missing samples mean no detection. Keep only relative times, boxes and confidence.
    samples = defaultdict(list)
    with (Path(__file__).parent / "fixtures" / "person_walk_2fps.csv").open() as f:
        for row in csv.DictReader(f):
            x1, y1, x2, y2 = (float(row[k]) for k in ("x1", "y1", "x2", "y2"))
            box = tuple(round(v * 1000) for v in (x1, y1, x2 - x1, y2 - y1))
            samples[int(row["elapsed_ms"])].append(
                Detection("person", float(row["confidence"]), box, (x1, y1, x2, y2))
            )

    jpeg = BytesIO()
    Image.new("RGB", (320, 180)).save(jpeg, "JPEG")
    tracker = SmartDetectTracker("test", SnapshotRingBuffer(), person_reentry_ms=reentry_ms)
    events = []
    for ms in range(0, max(samples) + 30_000, 500):
        events.extend(tracker.update(samples.get(ms, []), jpeg.getvalue(), wall_ms=100_000 + ms, stream_ms=ms))

    assert [e["edgeType"] for e in events if e["edgeType"] != "moving"] == ["enter", "leave"] * visits
    for event in events:
        if event["edgeType"] == "leave":
            (snapshot,) = event["smartDetectSnapshots"]
            assert snapshot["smartDetectSnapshotType"] == "person"
