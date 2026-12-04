from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from keystone.aiport_detector import (
    Detection,
    SmartDetectTracker,
    SnapshotRingBuffer,
    crop_detection_jpeg,
    parse_protect_lines,
)


def _frame(color):
    buf = BytesIO()
    Image.new("RGB", (320, 180), color).save(buf, format="JPEG")
    return buf.getvalue()


@pytest.mark.parametrize("kind", ["person", "vehicle", "animal"])
def test_event_color_tracks_best_snapshot(kind):
    tracker = SmartDetectTracker(device_id="CAM", snapshots=SnapshotRingBuffer())
    box = (100, 100, 700, 700)
    norm = (0.1, 0.1, 0.8, 0.8)
    for t, hue, score, edge in [(1000, "blue", 0.86, "enter"), (2000, "red", 0.92, "moving")]:
        det = Detection(kind, score, box, norm)
        (payload,) = tracker.update([det], _frame(hue), wall_ms=t, stream_ms=t)
        assert payload["edgeType"] == edge
        expected = None if kind == "animal" else {"val": hue, "confidence": 100}
        assert payload["descriptors"][0]["attributes"]["color"] == expected
    (leave,) = tracker.update([], b"", wall_ms=7000, stream_ms=7000)
    desc = leave["descriptors"][0]
    assert desc["attributes"]["color"] == expected
    assert leave["trackerIDAttrMap"][str(desc["trackerID"])].get("color") == expected


def test_unavailable_crop_preserves_enter_event():
    tracker = SmartDetectTracker(device_id="CAM", snapshots=SnapshotRingBuffer())
    det = Detection("person", 0.95, (0, 0, 500, 500), (0, 0, 0.5, 0.5))
    (enter,) = tracker.update([det], b"", wall_ms=1000, stream_ms=0)
    assert enter["descriptors"][0]["attributes"]["color"] is None


def _walking_person(x):
    return Detection("person", 0.92, (x, 250, 130, 500), (x / 1000, 0.25, (x + 130) / 1000, 0.75))


@pytest.mark.parametrize("positions", [
    [(100 + step * 120, 700 - step * 120) for step in range(6)],  # walk past one another
    [(100 + step * 100, 250 + step * 100) for step in range(4)],  # parallel, one box apart
])
def test_two_walkers_keep_distinct_ids_and_snapshots(positions):
    tracker = SmartDetectTracker(device_id="CAM", snapshots=SnapshotRingBuffer())
    frame = _frame("blue")
    for step, (first_x, second_x) in enumerate(positions):
        first, second = _walking_person(first_x), _walking_person(second_x)
        people = [second, first] if step % 2 else [first, second]
        t = 1000 + step * 500
        (payload,) = tracker.update(people, frame, wall_ms=t, stream_ms=t)
        boxes = {d["trackerID"]: d["coord"] for d in payload["descriptors"]}
        if step == 0:
            first_id, second_id = sorted(boxes, key=boxes.get)
        assert boxes == {first_id: list(first.box_1000), second_id: list(second.box_1000)}

    (leave,) = tracker.update([], frame, wall_ms=7500, stream_ms=7500)
    assert {s["trackerID"] for s in leave["smartDetectSnapshots"]} == {first_id, second_id}


def test_walking_person_reacquired_after_one_missing_sample():
    tracker = SmartDetectTracker(device_id="CAM", snapshots=SnapshotRingBuffer())
    frame = _frame("blue")
    for t, boxes in [(1000, [100]), (1500, [210]), (2000, []), (2500, [430])]:
        (payload,) = tracker.update([_walking_person(x) for x in boxes], frame, wall_ms=t, stream_ms=t)
        assert len(payload["descriptors"]) == 1
    (leave,) = tracker.update([], frame, wall_ms=7000, stream_ms=7000)
    assert len(leave["smartDetectSnapshots"]) == 1


@pytest.mark.parametrize("arrivals", [[20], [840, 50]])
def test_different_edge_or_multiple_returns_start_a_fresh_event(arrivals):
    tracker = SmartDetectTracker("CAM", SnapshotRingBuffer(), person_reentry_ms=8000)
    frame = _frame("blue")
    (first,) = tracker.update([_walking_person(850)], frame, wall_ms=1000, stream_ms=1000)
    assert tracker.update([], frame, wall_ms=5000, stream_ms=5000) == []

    leave, enter = tracker.update(
        [_walking_person(x) for x in arrivals], frame, wall_ms=6000, stream_ms=6000,
    )
    assert [leave["edgeType"], enter["edgeType"]] == ["leave", "enter"]
    old_id = first["descriptors"][0]["trackerID"]
    assert [s["trackerID"] for s in leave["smartDetectSnapshots"]] == [old_id]
    new_ids = {d["trackerID"] for d in enter["descriptors"]}
    assert len(new_ids) == len(arrivals) and old_id not in new_ids
    (last_leave,) = tracker.update([], frame, wall_ms=15500, stream_ms=15500)
    assert {s["trackerID"] for s in last_leave["smartDetectSnapshots"]} == new_ids


def test_return_after_deadline_gets_new_person_id():
    tracker = SmartDetectTracker("CAM", SnapshotRingBuffer(), person_reentry_ms=8000)
    frame = _frame("blue")
    people = [_walking_person(850)]
    (first,) = tracker.update(people, frame, wall_ms=1000, stream_ms=1000)
    assert tracker.update([], frame, wall_ms=5000, stream_ms=5000) == []
    (leave,) = tracker.update([], frame, wall_ms=9000, stream_ms=9000)
    assert leave["edgeType"] == "leave"
    assert not tracker.active
    (new,) = tracker.update(people, frame, wall_ms=9500, stream_ms=9500)
    assert new["edgeType"] == "enter"
    assert new["descriptors"][0]["trackerID"] != first["descriptors"][0]["trackerID"]


def test_person_return_after_unsampled_gap_past_deadline():
    tracker = SmartDetectTracker("CAM", SnapshotRingBuffer(), person_reentry_ms=8000)
    frame = _frame("blue")
    people = [_walking_person(850)]
    (first,) = tracker.update(people, frame, wall_ms=1000, stream_ms=1000)
    leave, enter = tracker.update(people, frame, wall_ms=20000, stream_ms=20000)
    assert [leave["edgeType"], enter["edgeType"]] == ["leave", "enter"]
    assert enter["descriptors"][0]["trackerID"] != first["descriptors"][0]["trackerID"]


def test_parked_vehicle_in_every_frame_does_not_interrupt_person_reentry():
    tracker = SmartDetectTracker("CAM", SnapshotRingBuffer(), person_reentry_ms=25000)
    frame = _frame("blue")
    person = _walking_person(850)
    parked = Detection("vehicle", 0.95, (100, 300, 200, 100), (0.10, 0.30, 0.30, 0.40), "car")
    tracker.seed_baseline([parked], wall_ms=1000)
    events = []
    for ms in range(1000, 39000, 500):
        detections = [parked, person] if ms <= 2500 or ms == 11500 else [parked]
        events.extend(tracker.update(detections, frame, wall_ms=ms, stream_ms=ms))
    assert [e["edgeType"] for e in events if e["edgeType"] != "moving"] == ["enter", "leave"]
    (snapshot,) = events[-1]["smartDetectSnapshots"]
    assert snapshot["smartDetectSnapshotType"] == "person"


@pytest.mark.parametrize(("arrival", "expected_edges"), [(850, ["moving"]), (20, ["leave", "enter"])])
def test_return_on_first_sample_past_leave_grace(arrival, expected_edges):
    tracker = SmartDetectTracker("CAM", SnapshotRingBuffer(), person_reentry_ms=8000)
    frame = _frame("blue")
    (first,) = tracker.update([_walking_person(850)], frame, wall_ms=1000, stream_ms=1000)
    tracker.update([], frame, wall_ms=4500, stream_ms=4500)
    events = tracker.update([_walking_person(arrival)], frame, wall_ms=5000, stream_ms=5000)
    assert [e["edgeType"] for e in events] == expected_edges
    original_id = first["descriptors"][0]["trackerID"]
    current_id = events[-1]["descriptors"][0]["trackerID"]
    assert (current_id == original_id) == (arrival == 850)


def test_return_does_not_cross_a_line_while_out_of_view():
    lines = parse_protect_lines({"1": {"coord": [700, 620, 1000, 620, 800, 500], "objectTypes": ["person"]}})
    tracker = SmartDetectTracker("CAM", SnapshotRingBuffer(), lines=lines, person_reentry_ms=8000)
    frame = _frame("blue")
    before = _walking_person(850)
    (enter,) = tracker.update([before], frame, wall_ms=1000, stream_ms=1000)
    assert tracker.update([], frame, wall_ms=5000, stream_ms=5000) == []

    # Return on the same edge, with the ground anchor now on the other side of the line.
    after = Detection("person", 0.94, (850, 80, 130, 500), (0.85, 0.08, 0.98, 0.58))
    (moving,) = tracker.update([after], frame, wall_ms=6000, stream_ms=6000)
    assert moving["edgeType"] == "moving" and moving["linesStatus"] is None
    assert enter["descriptors"][0]["trackerID"] == moving["descriptors"][0]["trackerID"]

    # A crossing observed subsequently in frame still counts.
    (crossed,) = tracker.update([before], frame, wall_ms=6500, stream_ms=6500)
    assert crossed["linesStatus"]["1"]["person"]["crosslineA2BAdd"] == 1


def _canvas(rect: tuple[int, int, int, int], size: tuple[int, int] = (1920, 1080)) -> bytes:
    img = Image.new("RGB", size, "black")
    img.paste("white", rect)
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=95)
    return buf.getvalue()


def _norm(rect, size=(1920, 1080)):
    x1, y1, x2, y2 = rect
    return (x1 / size[0], y1 / size[1], x2 / size[0], y2 / size[1])


@pytest.mark.parametrize(
    ("rect", "side", "region"),
    [
        ((900, 300, 1000, 800), 512, 650),  # tall person: 1.3 x 500px square, capped at 512
        ((1850, 700, 1910, 900), 260, 260),  # at the right edge: shifted inside, never squashed
        ((800, 0, 1200, 1080), 512, 1080),  # taller than the frame: clamped to the frame height
    ],
)
def test_detection_snapshot_is_square_around_whole_box(rect, side, region):
    jpeg, w, h = crop_detection_jpeg(_canvas(rect), _norm(rect))
    assert (w, h) == (side, side)
    with Image.open(BytesIO(jpeg)) as img:
        assert img.size == (side, side)
        white = float((np.asarray(img.convert("L")) > 128).mean())
    # The whole box is inside the square, at its true aspect ratio (no stretching).
    box_area = (rect[2] - rect[0]) * (rect[3] - rect[1])
    assert white == pytest.approx(box_area / region**2, abs=0.02)


def test_leave_snapshots_are_square_and_full_fov_keeps_frame_resolution():
    snapshots = SnapshotRingBuffer()
    tracker = SmartDetectTracker(device_id="CAM", snapshots=snapshots)
    rect = (900, 300, 1000, 800)
    det = Detection("person", 0.95, (468, 277, 52, 463), _norm(rect))
    tracker.update([det], _canvas(rect), wall_ms=1000, stream_ms=0)
    (leave,) = tracker.update([], b"", wall_ms=7000, stream_ms=6000)
    (snap,) = leave["smartDetectSnapshots"]
    assert (snap["smartDetectSnapshotWidth"], snap["smartDetectSnapshotHeight"]) == (512, 512)
    with Image.open(BytesIO(snapshots.get(snap["smartDetectSnapshot"]))) as img:
        assert img.size == (512, 512)
    assert (leave["smartDetectSnapshotFullFoVWidth"], leave["smartDetectSnapshotFullFoVHeight"]) == (1920, 1080)
