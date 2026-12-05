import csv
from collections import defaultdict
from io import BytesIO
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from keystone.aiport_detector import Detection, SmartDetectTracker, SnapshotRingBuffer

# Motion-gated YOLOX-M person boxes sampled at 2 fps from the recording in #146, starting at the
# first enter. The walker pauses in view, then exits and returns through two frame edges.
# Missing samples mean no detection. Keep only relative times, boxes and confidence.
_FIXTURE = Path(__file__).parent / "fixtures" / "person_walk_2fps.csv"
# The recorded 2 fps, and the default 1 fps starting on either recorded sample.
SAMPLINGS = [(500, 0), (1000, 0), (1000, 500)]


def _samples() -> dict[int, list[Detection]]:
    samples = defaultdict(list)
    with _FIXTURE.open() as f:
        for row in csv.DictReader(f):
            x1, y1, x2, y2 = (float(row[k]) for k in ("x1", "y1", "x2", "y2"))
            box = tuple(round(v * 1000) for v in (x1, y1, x2 - x1, y2 - y1))
            samples[int(row["elapsed_ms"])].append(Detection("person", float(row["confidence"]), box, (x1, y1, x2, y2)))
    return samples


def _jpeg(detections: list[Detection]) -> bytes:
    """Gray frame with the walker painted in one outfit, so a return can be recognized by color."""
    img = Image.new("RGB", (960, 540), (128, 128, 128))
    draw = ImageDraw.Draw(img)
    for det in detections:
        x1, y1, x2, y2 = det.box_norm
        draw.rectangle((x1 * 960, y1 * 540, x2 * 960, y2 * 540), fill="red")
    buf = BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def _replay(step: int, offset: int, reentry_ms: int = 0) -> list[dict]:
    samples = _samples()
    tracker = SmartDetectTracker("test", SnapshotRingBuffer(), reentry_ms=reentry_ms)
    events = []
    for ms in range(offset, max(samples) + 30_000, step):
        detections = samples.get(ms, [])
        events.extend(tracker.update(detections, _jpeg(detections), wall_ms=100_000 + ms, stream_ms=ms))
    return events


@pytest.mark.parametrize(("step", "offset"), SAMPLINGS)
def test_replay_gives_one_person_snapshot_per_visit(step, offset):
    events = _replay(step, offset)
    # The pause stays in the first visit; leaving view twice makes three visits.
    assert [e["edgeType"] for e in events if e["edgeType"] != "moving"] == ["enter", "leave"] * 3
    for event in events:
        if event["edgeType"] == "leave":
            (snapshot,) = event["smartDetectSnapshots"]
            assert snapshot["smartDetectSnapshotType"] == "person"


@pytest.mark.parametrize(("step", "offset"), SAMPLINGS)
def test_replay_with_reentry_is_one_event(step, offset):
    events = _replay(step, offset, reentry_ms=25_000)
    assert [e["edgeType"] for e in events if e["edgeType"] != "moving"] == ["enter", "leave"]
    (snapshot,) = events[-1]["smartDetectSnapshots"]
    assert snapshot["smartDetectSnapshotType"] == "person"
