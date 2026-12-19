import json

import pytest
from PIL import Image

from release_control.agent import prelabel as pl
from release_control.showcase import review


class FakeClient:
    def __init__(self, shapes):
        self.shapes = shapes

    def get_job_annotations(self):
        return {"shapes": self.shapes}


def sh(frame, pts, lid=1):
    return {"type": "rectangle", "frame": frame, "label_id": lid, "points": pts}


@pytest.fixture
def env(tmp_path, monkeypatch):
    imgs = []
    for i in range(3):
        p = tmp_path / f"im{i}.png"
        Image.new("RGB", (200, 100), (30, 30, 30)).save(p)
        imgs.append(str(p))
    meta = [
        {"frame": 0, "points": [10, 10, 60, 60], "label": "person", "confidence": 0.9},
        {"frame": 0, "points": [100, 10, 150, 60], "label": "car", "confidence": 0.8},
        {"frame": 1, "points": [20, 20, 80, 80], "label": "person", "confidence": 0.3},
        {"frame": 2, "points": [5, 5, 50, 50], "label": "car", "confidence": 0.7},
    ]
    mp = tmp_path / "prelabel_meta.json"
    mp.write_text(json.dumps({"shapes": meta}), encoding="utf-8")
    monkeypatch.setattr(pl, "META_PATH", mp)
    monkeypatch.setattr(review, "PROVENANCE_PATH", tmp_path / "provenance.json")
    session = {"image_files": imgs, "label_map": {"person": 1, "car": 2}, "job_id": 7,
               "task_id": 3, "cvat_host": "http://localhost:8080"}
    return session


def ai_shapes():
    return [sh(0, [10, 10, 60, 60], 1), sh(0, [100, 10, 150, 60], 2),
            sh(1, [20, 20, 80, 80], 1), sh(2, [5, 5, 50, 50], 2)]


def test_no_change_stays_unreviewed(env):
    r = review.sync_human_corrections(env, FakeClient(ai_shapes()))
    assert r["changed"] == [] and r["unchanged_count"] == 3
    prov = json.loads(review.PROVENANCE_PATH.read_text())
    assert all(v["review_status"] == "unreviewed" for v in prov["frames"].values())
    assert all(b["provenance"] == "AI_CREATED" for v in prov["frames"].values() for b in v["boxes"])


def test_diff_kinds_and_idempotent(env):
    shapes = ai_shapes()
    shapes[0] = sh(0, [14, 12, 66, 64], 1)       # moved (IoU still high)
    shapes[1] = sh(0, [100, 10, 150, 60], 1)     # relabelled car->person
    shapes.pop(3)                                 # frame 2 removed
    shapes.append(sh(1, [120, 40, 190, 95], 2))   # added in frame 1
    c = FakeClient(shapes)
    r = review.sync_human_corrections(env, c)
    kinds = {(x["frame"], x["change"]): x["provenance"] for x in r["changed"]}
    assert kinds == {(0, "moved"): "AI_CREATED->HUMAN_EDITED",
                     (0, "relabelled"): "AI_CREATED->HUMAN_EDITED",
                     (2, "removed"): "AI_CREATED->HUMAN_REMOVED",
                     (1, "added"): "HUMAN_CREATED"}
    assert r["reviewed_frames"] == [0, 1, 2] and r["unchanged_count"] == 0
    first = review.PROVENANCE_PATH.read_text()
    r2 = review.sync_human_corrections(env, c)
    assert r2 == r and review.PROVENANCE_PATH.read_text() == first


def test_partial_review_and_cards(env):
    shapes = ai_shapes()
    shapes[3] = sh(2, [8, 8, 52, 52], 2)  # only frame 2 edited
    c = FakeClient(shapes)
    r = review.sync_human_corrections(env, c)
    assert r["reviewed_frames"] == [2] and r["unchanged_count"] == 2
    cards = review.get_priority_cards(env, 3, client=c)
    assert len(cards) == 3
    by = {x["frame"]: x for x in cards}
    assert by[2]["review_status"] == "reviewed" and by[0]["review_status"] == "unreviewed"
    assert by[2]["confidence"] == 0.7 and by[1]["confidence"] == 0.3
    # human-edited box must not be treated as confidence 0 -> frame 2 risk below max-uncertainty case
    assert all(x["thumb_url"] == f"/api/showcase/image/{x['frame']}?mode=raw" for x in cards)
    assert "tasks/3/jobs/7?frame=" in cards[0]["cvat_frame_url"]


@pytest.mark.parametrize("mode", ["raw", "ai", "reviewed", "diff"])
def test_render_png(env, mode):
    import io
    shapes = ai_shapes()
    shapes[0] = sh(0, [14, 12, 66, 64], 1)
    png = review.render_frame(env, 0, mode, client=FakeClient(shapes))
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    assert Image.open(io.BytesIO(png)).size == (200, 100)


def test_render_diff_colours_differ_from_raw(env):
    import io
    raw = Image.open(io.BytesIO(review.render_frame(env, 0, "raw"))).convert("RGB")
    d = Image.open(io.BytesIO(review.render_frame(env, 0, "diff", client=FakeClient(ai_shapes())))).convert("RGB")
    assert d.getpixel((10, 30)) == (40, 180, 70) and raw.getpixel((10, 30)) == (30, 30, 30)


def test_bad_mode_and_frame(env):
    with pytest.raises(ValueError):
        review.render_frame(env, 0, "nope")
    with pytest.raises(IndexError):
        review.render_frame(env, 9, "raw")
