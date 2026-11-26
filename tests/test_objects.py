"""Object check logic on made-up detector boxes (no model, no GPU):  python -m pytest tests  or  python tests/test_objects.py"""
import numpy as np

from rollout_diff import objects

# Sizes and scores as measured on the spinning-table runs: at the start the cube scores highest (about 0.5);
# the basket (0.4 here) outscores the cube inside it (0.3); flat red tape scores about 0.32.
CUBE, BASKET, TAPE = (36, 36), (140, 140), (56, 23)          # box sizes in pixels (w, h)


def box(cx, cy, wh, score):
    w, h = wh
    return [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, score]


def fake_run(where, n=60):
    """`where(k)` -> list of boxes in frame k. Returns frames (only the count matters) and installs the boxes."""
    frames = np.zeros((n, 288, 384, 3), np.uint8)
    BOXES[id(frames)] = where
    return frames


BOXES = {}
objects.detect = lambda frames, idx, query, min_score=0: [np.array(BOXES[id(frames)](k) or np.zeros((0, 5))).reshape(-1, 5)
                                                          for k in idx]


def good(k):                                   # cube on the table, then carried into the basket at frame 40
    cube = box(100, 40, CUBE, 0.5) if k < 30 else box(250, 80, CUBE, 0.3) if k >= 40 else None
    return [b for b in (box(269, 81, BASKET, 0.42), box(251, 149, TAPE, 0.32), cube) if b]


def knocked_off(k):                            # cube falls to the floor at frame 25, hidden by the arm before
    cube = box(100, 40, CUBE, 0.5) if k < 20 else box(194, 217, CUBE, 0.4) if k >= 25 else None
    return [b for b in (box(269, 81, BASKET, 0.42), box(251, 149, TAPE, 0.32), cube) if b]


def gone(k):                                   # cube never reaches the basket and leaves the picture at frame 33
    cube = box(100, 40, CUBE, 0.5) if k < 34 else None
    return [b for b in (box(269, 81, BASKET, 0.42), box(251, 149, TAPE, 0.32), cube) if b]


def moved_basket(k):                           # the basket stands further left; the cube is carried into it
    cube = box(100, 40, CUBE, 0.5) if k < 30 else box(120, 80, CUBE, 0.3) if k >= 40 else None
    return [b for b in (box(130, 81, BASKET, 0.42), box(251, 149, TAPE, 0.32), cube) if b]


def test_good_run_passes():
    items, *_ = objects.object_items(fake_run(good), fake_run(good), "cube", log=lambda *_: None)
    assert [it["kind"] for it in items] == ["OBJECT OK"]


def test_knocked_off_found_with_landing_time():
    items, *_ = objects.object_items(fake_run(good), fake_run(knocked_off), "cube", log=lambda *_: None)
    assert len(items) == 1 and "ends" in items[0]["text"]
    assert items[0]["b_frame"] == 25                         # refined to the single frame it lands


def test_gone_found_with_last_seen():
    items, *_ = objects.object_items(fake_run(good), fake_run(gone), "cube", log=lambda *_: None)
    assert len(items) == 1 and "not seen" in items[0]["text"] and items[0]["b_frame"] == 33


def test_target_moved_passes_only_with_target():
    a, b = fake_run(good), fake_run(moved_basket)
    kinds = lambda items: [it["kind"] for it in items]
    assert kinds(objects.object_items(a, b, "cube", log=lambda *_: None, target="basket")[0]) == ["OBJECT OK"]
    assert kinds(objects.object_items(a, b, "cube", log=lambda *_: None)[0]) == ["OBJECT"]   # elsewhere in the picture


def test_target_knocked_off_is_outside():
    items, *_ = objects.object_items(fake_run(good), fake_run(knocked_off), "cube", log=lambda *_: None, target="basket")
    assert len(items) == 1 and "outside the basket" in items[0]["text"] and items[0]["b_frame"] == 25


def test_early_end_fails_unless_object_confirmed():
    from rollout_diff.report import summary
    res = dict(fps=10, trim_a=(0, 100), trim_b=(0, 60),       # B's video stops 3 s before A's (the return to rest)
               items=[dict(kind="ENDS EARLY", a=[70, 99], b=None, frames=30, step=59)])
    ok = [dict(kind="OBJECT OK", b_frame=59, text="cube ends inside the basket, like in A")]
    assert summary(res, 1.0)[1] == "FAIL"
    assert summary(res, 1.0, None, ok)[1] == "PASS"
    res = dict(fps=10, trim_a=(0, 70), trim_b=(0, 100),       # the other way round: B goes on after A's end
               items=[dict(kind="MORE TIME", a=[69, 69], b=[69, 99], slower=0, extra=30, frames=30, step=69)])
    assert summary(res, 1.0)[1] == "FAIL"
    assert summary(res, 1.0, None, ok)[1] == "PASS"


def test_missing_end_in_reference_fails():
    items, *_ = objects.object_items(fake_run(gone), fake_run(good), "cube", log=lambda *_: None)
    assert [it["kind"] for it in items] == ["OBJECT"] and "bad reference" in items[0]["text"]


def test_different_color_object_fails():
    a = fake_run(good)
    b = fake_run(good)
    a[:, 62:98, 232:268] = (20, 120, 230)    # blue cube in A
    b[:, 62:98, 232:268] = (30, 200, 70)     # green cube in B
    items, *_ = objects.object_items(a, b, "cube", log=lambda *_: None, target="basket")
    assert [it["kind"] for it in items] == ["OBJECT"] and "color differs" in items[0]["text"]
    # Same color under slightly different brightness still passes
    b2 = fake_run(good)
    b2[:, 62:98, 232:268] = (15, 100, 195)   # darker blue cube in B
    items2, *_ = objects.object_items(a, b2, "cube", log=lambda *_: None, target="basket")
    assert [it["kind"] for it in items2] == ["OBJECT OK"]


if __name__ == "__main__":
    test_good_run_passes()
    test_knocked_off_found_with_landing_time()
    test_gone_found_with_last_seen()
    test_target_moved_passes_only_with_target()
    test_target_knocked_off_is_outside()
    test_early_end_fails_unless_object_confirmed()
    test_missing_end_in_reference_fails()
    test_different_color_object_fails()
    print("ok")
