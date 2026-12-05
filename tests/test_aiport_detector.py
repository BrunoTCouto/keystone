from io import BytesIO

import numpy as np
import pytest
from PIL import Image, ImageDraw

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


def _person(x, y=0.25, w=0.13, h=0.5):
    return Detection("person", 0.92, tuple(round(v * 1000) for v in (x, y, w, h)), (x, y, x + w, y + h))


@pytest.mark.parametrize("positions", [
    [(100 + step * 120, 700 - step * 120) for step in range(6)],  # walk past one another
    [(100 + step * 100, 250 + step * 100) for step in range(4)],  # parallel, one box apart
])
def test_two_walkers_keep_distinct_ids_and_snapshots(positions):
    tracker = SmartDetectTracker(device_id="CAM", snapshots=SnapshotRingBuffer())
    frame = _frame("blue")
    for step, (first_x, second_x) in enumerate(positions):
        first, second = _person(first_x / 1000), _person(second_x / 1000)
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
        (payload,) = tracker.update([_person(x / 1000) for x in boxes], frame, wall_ms=t, stream_ms=t)
        assert len(payload["descriptors"]) == 1
    (leave,) = tracker.update([], frame, wall_ms=7000, stream_ms=7000)
    assert len(leave["smartDetectSnapshots"]) == 1


def test_walker_who_turns_back_keeps_one_snapshot():
    tracker = SmartDetectTracker(device_id="CAM", snapshots=SnapshotRingBuffer())
    frame = _frame("blue")
    for step, x in enumerate([100, 200, 300, 400, 500, 420, 340, 260]):
        tracker.update([_person(x / 1000)], frame, wall_ms=1000 + step * 500, stream_ms=1000 + step * 500)
    (leave,) = tracker.update([], frame, wall_ms=12_000, stream_ms=12_000)
    # The reversal falls outside the constant-velocity prediction; the leave merges the two fragments.
    assert len(leave["smartDetectSnapshots"]) == 1


def test_vehicle_that_parks_and_drives_off_is_reported_once():
    tracker = SmartDetectTracker(device_id="CAM", snapshots=SnapshotRingBuffer())
    frame = _frame("blue")
    for step, t in enumerate(range(1000, 30_000, 500)):
        pacing = 50 + 20 * (step % 10 if (step // 10) % 2 == 0 else 10 - step % 10)
        x = 0.5 if t < 22_000 else 0.5 + 0.05 * (t - 22_000) / 500
        car = Detection("vehicle", 0.95, (round(x * 1000), 600, 250, 150), (x, 0.6, x + 0.25, 0.75), "car")
        tracker.update([_person(pacing / 1000), car], frame, wall_ms=t, stream_ms=t)
    (leave,) = tracker.update([], frame, wall_ms=40_000, stream_ms=40_000)
    # Waking from stationary gives the car a new tracker ID within the same event: still one car.
    types = sorted(s["smartDetectSnapshotType"] for s in leave["smartDetectSnapshots"])
    assert types == ["person", "vehicle"]


def _scene(*objects):
    """Gray frame with each (detection, color) painted as a solid box."""
    img = Image.new("RGB", (960, 540), (128, 128, 128))
    draw = ImageDraw.Draw(img)
    for det, color in objects:
        x1, y1, x2, y2 = det.box_norm
        draw.rectangle((x1 * 960, y1 * 540, x2 * 960, y2 * 540), fill=color)
    buf = BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def _left_view(tracker, *people):
    """``people`` ((detection, color)) are seen at 1 s, then nothing; the event waits for them."""
    (enter,) = tracker.update([d for d, _ in people], _scene(*people), wall_ms=1000, stream_ms=1000)
    assert tracker.update([], _scene(), wall_ms=5000, stream_ms=5000) == []
    return {color: desc["trackerID"] for (_, color), desc in zip(people, enter["descriptors"], strict=True)}


def test_returning_person_who_looks_the_same_keeps_their_event():
    tracker = SmartDetectTracker("CAM", SnapshotRingBuffer(), reentry_ms=8000)
    ids = _left_view(tracker, (_person(0.85), "red"))
    back = _person(0.84, y=0.3)
    (moving,) = tracker.update([back], _scene((back, "red")), wall_ms=6000, stream_ms=6000)
    assert moving["edgeType"] == "moving"
    assert moving["descriptors"][0]["trackerID"] == ids["red"]
    assert tracker.update([], _scene(), wall_ms=13_000, stream_ms=13_000) == []  # waiting again
    (leave,) = tracker.update([], _scene(), wall_ms=14_000, stream_ms=14_000)  # 8 s after the last sighting
    assert [s["trackerID"] for s in leave["smartDetectSnapshots"]] == [ids["red"]]


def test_people_who_return_together_get_their_own_ids_back():
    tracker = SmartDetectTracker("CAM", SnapshotRingBuffer(), reentry_ms=8000)
    right, bottom = _person(0.85), _person(0.40, y=0.48)
    ids = _left_view(tracker, (right, "red"), (bottom, "blue"))
    back = [(_person(0.41, y=0.47), "blue"), (_person(0.86, y=0.27), "red")]
    (moving,) = tracker.update([d for d, _ in back], _scene(*back), wall_ms=6000, stream_ms=6000)
    assert moving["edgeType"] == "moving"
    assert {d["trackerID"]: d["coord"] for d in moving["descriptors"]} == {
        ids[color]: list(det.box_1000) for det, color in back
    }


@pytest.mark.parametrize("arrivals", [
    [(0.84, "blue")],  # same spot, different colors
    [(0.02, "red")],  # same colors, but in through another edge
    [(0.84, "blue"), (0.05, "green")],
])
def test_arrival_that_differs_or_comes_in_elsewhere_starts_a_new_event(arrivals):
    tracker = SmartDetectTracker("CAM", SnapshotRingBuffer(), reentry_ms=8000)
    ids = _left_view(tracker, (_person(0.85), "red"))
    people = [(_person(x), color) for x, color in arrivals]
    leave, enter = tracker.update([d for d, _ in people], _scene(*people), wall_ms=6000, stream_ms=6000)
    assert [leave["edgeType"], enter["edgeType"]] == ["leave", "enter"]
    assert [s["trackerID"] for s in leave["smartDetectSnapshots"]] == [ids["red"]]
    new_ids = {d["trackerID"] for d in enter["descriptors"]}
    assert len(new_ids) == len(arrivals) and ids["red"] not in new_ids


def test_return_without_color_evidence_starts_a_new_event():
    tracker = SmartDetectTracker("CAM", SnapshotRingBuffer(), reentry_ms=8000)
    ids = _left_view(tracker, (_person(0.85), "red"))
    leave, enter = tracker.update([_person(0.85)], b"", wall_ms=6000, stream_ms=6000)
    assert [leave["edgeType"], enter["edgeType"]] == ["leave", "enter"]
    assert enter["descriptors"][0]["trackerID"] != ids["red"]


def test_wait_for_return_ends_at_deadline():
    tracker = SmartDetectTracker("CAM", SnapshotRingBuffer(), reentry_ms=8000)
    ids = _left_view(tracker, (_person(0.85), "red"))
    assert tracker.update([], _scene(), wall_ms=8500, stream_ms=8500) == []
    (leave,) = tracker.update([], _scene(), wall_ms=9000, stream_ms=9000)
    assert leave["edgeType"] == "leave" and not tracker.active
    again = _person(0.85)
    (enter,) = tracker.update([again], _scene((again, "red")), wall_ms=9500, stream_ms=9500)
    assert enter["edgeType"] == "enter" and enter["descriptors"][0]["trackerID"] != ids["red"]


def test_parked_vehicle_in_every_frame_does_not_interrupt_the_wait():
    tracker = SmartDetectTracker("CAM", SnapshotRingBuffer(), reentry_ms=25_000)
    person = _person(0.85)
    parked = Detection("vehicle", 0.95, (100, 300, 200, 100), (0.10, 0.30, 0.30, 0.40), "car")
    tracker.seed_baseline([parked], wall_ms=1000)
    events = []
    for ms in range(1000, 39_000, 500):
        here = ms <= 2500 or ms == 11_500
        scene = _scene((parked, "white"), (person, "red")) if here else _scene((parked, "white"))
        events.extend(tracker.update([parked, person] if here else [parked], scene, wall_ms=ms, stream_ms=ms))
    assert [e["edgeType"] for e in events if e["edgeType"] != "moving"] == ["enter", "leave"]
    (snapshot,) = events[-1]["smartDetectSnapshots"]
    assert snapshot["smartDetectSnapshotType"] == "person"


def test_return_does_not_cross_a_line_while_out_of_view():
    lines = parse_protect_lines({"1": {"coord": [700, 620, 1000, 620, 800, 500], "objectTypes": ["person"]}})
    tracker = SmartDetectTracker("CAM", SnapshotRingBuffer(), lines=lines, reentry_ms=8000)
    before = _person(0.85)
    ids = _left_view(tracker, (before, "red"))

    # Back through the same edge, with the ground anchor now on the other side of the line.
    after = _person(0.85, y=0.08)
    (moving,) = tracker.update([after], _scene((after, "red")), wall_ms=6000, stream_ms=6000)
    assert moving["edgeType"] == "moving" and moving["linesStatus"] is None
    assert moving["descriptors"][0]["trackerID"] == ids["red"]

    # A crossing observed subsequently in frame still counts.
    (crossed,) = tracker.update([before], _scene((before, "red")), wall_ms=6500, stream_ms=6500)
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
