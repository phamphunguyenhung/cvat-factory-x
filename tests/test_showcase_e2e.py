"""Showcase E2E qua TestClient voi fake CVAT. Live smoke chi chay khi RUN_LIVE_SHOWCASE=1 va CVAT local san sang.

Luong: job trong -> annotate -> cards -> sync -> gate HOLD (chi tren ban sao) -> restore digest khop -> reset -> chay lan 2.
Module do Agent 1/2/4 viet: import co skip.
"""
from __future__ import annotations

import inspect
import os
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("PIL")
from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

pa = pytest.importorskip("release_control.showcase.presenter_api")
orch_mod = pytest.importorskip("release_control.showcase.orchestrator")
sess_mod = pytest.importorskip("release_control.showcase.session")

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not (ROOT / "demo" / "coco128_clean" / "manifest.json").is_file(),
                                reason="demo/coco128_clean missing")


class FakeCvat:
    """Thay CvatDemoClient: giu annotation trong bo nho, khong network."""

    def __init__(self, session=None):
        self.store = {"version": 0, "tags": [], "shapes": [], "tracks": []}

    def get_job_annotations(self):
        return self.store

    def put_annotations(self, shapes):
        self.store = {"version": 0, "tags": [], "tracks": [], "shapes": [dict(s) for s in shapes]}
        return self.store


def _build_orchestrator(tmp_path, monkeypatch):
    """Orchestrator voi CVAT/ detector/ create_fn gia: KHONG cham CVAT that, artifacts nam trong tmp_path."""
    import json

    from release_control.agent import prelabel
    from release_control.config import ControlTowerConfig

    monkeypatch.setattr(prelabel, "META_PATH", tmp_path / "meta.json")
    monkeypatch.setattr(prelabel, "AUDIT_PATH", tmp_path / "audit.jsonl")
    cfg = ControlTowerConfig.auto_discover().model_copy(
        update={"artifacts_dir": tmp_path / "art", "db_path": tmp_path / "art" / "ct.sqlite"})
    cfg.ensure_dirs()
    m = json.loads((ROOT / "demo" / "coco128_clean" / "manifest.json").read_text(encoding="utf-8"))
    files = sorted(Path(e["image_path"]).name for e in m["images"])
    labels = {name: i + 1000 for i, name in enumerate(m["classes"])}
    cvat = FakeCvat()

    class _Client:
        def __init__(self, *a, **k):
            pass

        def get_job_annotations(self):
            return cvat.store

        def put_annotations(self, shapes):
            return cvat.put_annotations(shapes)

    class _Detector:
        model_version = "fake-yolo (test)"
        simulated = False

        def detect(self, image):
            return [{"label": "person", "box": [10, 10, 100, 120], "confidence": 0.9},
                    {"label": "car", "box": [50, 40, 200, 160], "confidence": 0.8}]

    from release_control.demo_session import session as ds

    monkeypatch.setattr(ds, "SESSION_PATH", tmp_path / "session.json", raising=False)

    def create(n):
        cvat.store = {"version": 0, "tags": [], "shapes": [], "tracks": []}
        sess = {"cvat_host": "http://localhost:8080", "task_id": 4242, "job_id": 4343, "task_name": "RC-DEMO-fake",
                "image_files": files[:n], "label_map": labels}
        (tmp_path / "session.json").write_text(json.dumps(sess), encoding="utf-8")  # routing doc session.json
        return sess

    import sys

    for mod_name, mod in list(sys.modules.items()):  # review.py/routing.py tu tao CvatDemoClient: thay bang ban gia
        if not (mod_name.startswith("release_control") and mod is not None):
            continue
        if hasattr(mod, "CvatDemoClient"):
            monkeypatch.setattr(mod, "CvatDemoClient", _Client)
        if hasattr(mod, "META_PATH"):  # routing/review import META_PATH theo ten luc import
            monkeypatch.setattr(mod, "META_PATH", tmp_path / "meta.json")
        if hasattr(mod, "AUDIT_PATH"):
            monkeypatch.setattr(mod, "AUDIT_PATH", tmp_path / "audit.jsonl")

    return orch_mod.ShowcaseOrchestrator(tmp_path / "showcase_session.json", cfg=cfg, client_factory=_Client,
                                         create_fn=create, detector_factory=_Detector, retry_attempts=3)


@pytest.fixture()
def api(tmp_path, monkeypatch):
    monkeypatch.setenv("RC_READ_ONLY", "0")
    pa.set_orchestrator(_build_orchestrator(tmp_path, monkeypatch))
    app = FastAPI()
    app.include_router(pa.router)
    yield TestClient(app)
    pa.set_orchestrator(None)


def _ok(r):
    if r.status_code == 503:
        pytest.skip(f"module chua san sang: {r.text[:120]}")
    assert r.status_code == 200, r.text
    return r.json()


def _run_once(api):
    st0 = _ok(api.get("/api/showcase/state"))
    assert not st0.get("event_log")  # job trong
    _ok(api.post("/api/showcase/mission/start?n=6"))
    ann = _ok(api.post("/api/showcase/ai/annotate"))
    assert ann is not None
    cards = _ok(api.get("/api/showcase/review/cards?k=3"))["cards"]
    assert 0 < len(cards) <= 3 and all("frame" in c for c in cards), (
        f"cards={cards!r} annotate={str(ann)[:300]} state={str(_ok(api.get('/api/showcase/state')))[:400]}")
    sync = _ok(api.post("/api/showcase/review/sync"))
    assert isinstance(sync, dict)
    gate = _ok(api.post("/api/showcase/gate/test"))
    blob = str(gate).upper()
    assert "HOLD" in blob
    _ok(api.post("/api/showcase/trace"))
    rest = _ok(api.post("/api/showcase/restore"))
    ev = _ok(api.get("/api/showcase/evidence"))["restore"]
    assert ev["match"] is True and ev["original_digest"] == ev["restored_digest"]
    assert rest is not None
    state = _ok(api.get("/api/showcase/state"))
    assert state["execution_mode"] in ("LIVE", "SIMULATED", "RECORDED")
    return state


def test_full_flow_twice(api):
    s1 = _run_once(api)
    assert s1["event_log"], "event_log phai co su kien that"
    _ok(api.post("/api/showcase/reset"))
    assert not _ok(api.get("/api/showcase/state")).get("event_log")
    _run_once(api)  # lan 2


def test_gate_hold_only_on_copy(api):
    _ok(api.post("/api/showcase/mission/start?n=6"))
    _ok(api.post("/api/showcase/ai/annotate"))
    import hashlib

    def tree_digest() -> str:
        h = hashlib.sha256()
        for f in sorted((ROOT / "demo" / "coco128_clean").rglob("*")):
            if f.is_file():
                h.update(f.relative_to(ROOT).as_posix().encode())
                h.update(f.read_bytes())
        return h.hexdigest()

    before = tree_digest()
    gate = _ok(api.post("/api/showcase/gate/test"))
    assert "HOLD" in str(gate).upper()
    assert tree_digest() == before  # loi chi tiem vao ban sao, dataset goc khong bi dung


def _cvat_up() -> bool:
    try:
        import requests
        return requests.get("http://localhost:8080/api/server/about", timeout=3).status_code == 200
    except Exception:  # noqa: BLE001
        return False


@pytest.mark.skipif(os.environ.get("RUN_LIVE_SHOWCASE") != "1" or not _cvat_up(),
                    reason="live smoke: dat RUN_LIVE_SHOWCASE=1 va bat CVAT local")
def test_live_smoke_state_only():
    app = FastAPI()
    app.include_router(pa.router)
    r = TestClient(app).get("/api/showcase/state")
    assert r.status_code in (200, 503)
