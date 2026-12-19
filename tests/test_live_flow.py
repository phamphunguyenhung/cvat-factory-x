"""Live flow tests with a FAKE CVAT client (no network, no CVAT)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from release_control import cli_live
from release_control.agent.pull import pull_job_to_dataset
from release_control.config import ControlTowerConfig
from release_control.validators.gate import ValidationEngine

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "demo" / "coco128_clean"

pytestmark = pytest.mark.skipif(not (SRC / "manifest.json").is_file(), reason="demo/coco128_clean missing")


class FakeClient:
    """Mimics CvatDemoClient.get_job_annotations() with CVAT-style rectangles (pixel xtl,ytl,xbr,ybr)."""

    def __init__(self, shapes):
        self.shapes = shapes

    def get_job_annotations(self):
        return {"version": 0, "tags": [], "shapes": self.shapes, "tracks": []}


def _session(n=6):
    m = json.loads((SRC / "manifest.json").read_text(encoding="utf-8"))
    files = sorted(Path(e["image_path"]).name for e in m["images"])[:n]
    return {"cvat_host": "http://localhost:8080", "task_id": 999, "job_id": 888, "task_name": "RC-DEMO-test",
            "image_files": files, "label_map": {name: i + 1000 for i, name in enumerate(m["classes"])},
            "created_by": "release_control"}


def _shapes():
    # label_id 1000 = person (classes[0]); 1002 = car
    return [
        {"frame": 0, "type": "rectangle", "label_id": 1000, "points": [10, 10, 100, 120], "source": "auto"},
        {"frame": 0, "type": "rectangle", "label_id": 1002, "points": [50, 40, 200, 160], "source": "manual"},
        {"frame": 1, "type": "rectangle", "label_id": 1000, "points": [5, 5, 60, 90], "source": "auto"},
        {"frame": 2, "type": "polygon", "label_id": 1000, "points": [1, 2, 3, 4, 5, 6], "source": "auto"},
        {"frame": 99, "type": "rectangle", "label_id": 1000, "points": [1, 2, 30, 40]},
    ]


def test_pull_writes_valid_dataset(tmp_path):
    out = pull_job_to_dataset(_session(), tmp_path / "ds", client=FakeClient(_shapes()))
    m = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert len(m["images"]) == 6 and m["num_classes"] == 80
    assert m["source"]["scene_split_simulated"] is True
    assert m["source"]["skipped_shapes"]["non_rectangle"] == 1 and m["source"]["skipped_shapes"]["bad_frame"] == 1
    first = (out / m["images"][0]["label_path"]).read_text(encoding="utf-8").splitlines()
    assert [ln.split()[0] for ln in first] == ["0", "2"]
    assert all(0 <= float(v) <= 1 for ln in first for v in ln.split()[1:])
    rep = ValidationEngine.validate_dataset_report(out, contract={"expected_guideline_version": m["guideline_version"], "num_classes": 80})
    assert rep.passed, rep.issues


def test_live_tail_validate_inject_restore(tmp_path):
    cfg = ControlTowerConfig.auto_discover().model_copy(
        update={"artifacts_dir": tmp_path / "art", "db_path": tmp_path / "art" / "ct.sqlite"})
    cfg.ensure_dirs()
    st = cli_live.do_pull(_session(), cfg, client=FakeClient(_shapes()))
    assert st["validation"]["passed"] and st["n_boxes"] == 3
    assert cli_live.do_validate(cfg)["passed"]
    inj = cli_live.do_inject(cfg)
    assert inj["parse_ok"] and inj["evidence"] and inj["status"] == "HOLD"
    # injected copy is local only; pulled dataset untouched
    assert cli_live.do_validate(cfg)["passed"]
    rs = cli_live.do_restore(cfg)
    assert rs["digest_match"] and rs["passed"]
    assert "approver" in rs["note"]


def test_parser_has_live_commands():
    ap = cli_live.build_parser()
    ns = ap.parse_args(["live", "--no-wait", "--n", "10"])
    assert ns.no_wait and ns.n == 10
    for c in ("pull", "validate", "inject", "trace", "restore"):
        assert ap.parse_args([c]).cmd == c
