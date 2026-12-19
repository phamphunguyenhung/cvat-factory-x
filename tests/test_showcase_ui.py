from __future__ import annotations

import re
import threading
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from release_control.showcase import evidence_view, presenter_api


@pytest.fixture()
def png(tmp_path):
    a, b = tmp_path / "a.png", tmp_path / "b.png"
    Image.new("RGB", (40, 30), (10, 200, 10)).save(a)
    Image.new("RGB", (40, 30), (200, 10, 10)).save(b)
    return a, b


class FakeOrch:
    def __init__(self, png):
        self.png = png
        self.calls = []
        self.session = {"session_id": "m1", "image_count": 3, "execution_mode": "RECORDED", "event_log": [], "artifacts": {}}

    def state(self):
        return self.session

    def start_mission(self, n=12):
        self.calls.append("start")
        return {"ok": True, "n": n}

    def annotate(self):
        return {"ok": True}

    def sync_human(self):
        return {"changed": [], "unchanged_count": 3}

    def gate_test(self):
        a, b = self.png
        self.session["artifacts"]["gate"] = {
            "rule": "BLUR", "frame": 1, "expected": "pass", "observed": "fail", "evidence_source": "validator.json",
            "decision": "BLOCK", "reason": "mờ", "original_path": str(a), "corrupted_path": str(b),
        }
        return self.session["artifacts"]["gate"]

    def trace(self):
        return {"chain": ["CVAT Job", "Snapshot", "Release", "Training Run", "Model"]}

    def restore(self):
        self.session["artifacts"]["restore"] = {"original_digest": "x", "restored_digest": "x", "before": 1, "after": 2}
        return {}

    def reset_presentation(self):
        return {"ok": True}


@pytest.fixture()
def client(png):
    presenter_api.set_orchestrator(FakeOrch(png))
    app = FastAPI()
    app.include_router(presenter_api.router)
    app.add_api_route("/showcase", presenter_api.showcase_page)
    yield TestClient(app)
    presenter_api.set_orchestrator(None)


def test_state_and_page(client):
    assert client.get("/api/showcase/state").json()["session_id"] == "m1"
    r = client.get("/showcase")
    assert r.status_code == 200 and "START NEW MISSION" in r.text
    assert client.get("/api/showcase/asset/showcase.js").status_code == 200


def test_no_approve_endpoints():
    paths = " ".join(r.path for r in presenter_api.router.routes)
    assert not re.search(r"approve|publish|accept|ack", paths, re.I)


def test_ui_has_no_forbidden_text():
    static = Path(presenter_api._STATIC)
    css = (static / "showcase.css").read_text(encoding="utf-8")
    html = (static / "showcase.html").read_text(encoding="utf-8") + (static / "showcase.js").read_text(encoding="utf-8")
    assert "backdrop-filter" not in css
    assert not re.search(r"approve|publish|\bACK\b", html, re.I)


def test_gate_evidence_and_images(client):
    assert client.get("/api/showcase/evidence").json()["gate"]["available"] is False
    client.post("/api/showcase/gate/test")
    ev = client.get("/api/showcase/evidence").json()["gate"]
    assert ev["decision"] == "BLOCK" and ev["rule"] == "BLUR"
    img = client.get(ev["original_png_url"])
    assert img.status_code == 200 and img.content[:4] == b"\x89PNG"
    assert client.get(ev["corrupted_png_url"]).status_code == 200


def test_restore_evidence(client):
    client.post("/api/showcase/restore")
    r = client.get("/api/showcase/evidence").json()["restore"]
    assert r["match"] is True


def test_review_missing_is_503(client, monkeypatch):
    monkeypatch.setattr(presenter_api, "review", None)
    assert client.get("/api/showcase/review/cards").status_code == 503
    assert client.get("/api/showcase/image/0").status_code == 503


def test_write_lock_409(client):
    assert presenter_api._lock.acquire(blocking=False)
    try:
        assert client.post("/api/showcase/mission/start").status_code == 409
    finally:
        presenter_api._lock.release()


def test_no_orchestrator_503():
    presenter_api.set_orchestrator(None)
    orig = presenter_api.ShowcaseOrchestrator
    presenter_api.ShowcaseOrchestrator = None
    try:
        app = FastAPI()
        app.include_router(presenter_api.router)
        assert TestClient(app).get("/api/showcase/state").status_code == 503
    finally:
        presenter_api.ShowcaseOrchestrator = orig


def test_evidence_view_unavailable():
    assert evidence_view.restore_evidence({"artifacts": {}})["available"] is False
    assert evidence_view.render_evidence_image({"artifacts": {}}, "original") is None
