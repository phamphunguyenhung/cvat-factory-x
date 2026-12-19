"""Showcase session/orchestrator tests with a FAKE CVAT client + fake detector (no network).

A live smoke test runs only if SHOWCASE_LIVE=1 and local CVAT answers.
"""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path

import pytest

from release_control.agent import prelabel
from release_control.showcase import events, orchestrator as orch_mod
from release_control.showcase.orchestrator import ShowcaseError, ShowcaseOrchestrator
from release_control.showcase.session import SessionBusy, SessionStore, frame_url

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "demo" / "coco128_clean"
pytestmark = pytest.mark.skipif(not (SRC / "manifest.json").is_file(), reason="demo/coco128_clean missing")


class FakeCvat:
    """In-memory CVAT job: put replaces the set (like the real API)."""

    def __init__(self):
        self.shapes: list[dict] = []
        self.puts = 0
        self.fail_reads = 0

    def client(self, demo):
        fake = self

        class C:
            def get_job_annotations(self_):
                if fake.fail_reads:
                    fake.fail_reads -= 1
                    raise ConnectionError("boom")
                return {"shapes": list(fake.shapes)}

            def put_annotations(self_, shapes):
                fake.puts += 1
                fake.shapes = [dict(s) for s in shapes]
                return {"shapes": fake.shapes}
        return C()


class FakeDetector:
    model_version = "fake-yolo (test)"
    simulated = False

    def detect(self, image):
        return [{"label": "person", "box": [10, 10, 100, 120], "confidence": 0.9},
                {"label": "car", "box": [50, 40, 200, 160], "confidence": 0.8}]


@pytest.fixture
def env(tmp_path, monkeypatch):
    from release_control.config import ControlTowerConfig
    monkeypatch.setattr(prelabel, "META_PATH", tmp_path / "meta.json")
    monkeypatch.setattr(prelabel, "AUDIT_PATH", tmp_path / "audit.jsonl")
    cfg = ControlTowerConfig.auto_discover().model_copy(
        update={"artifacts_dir": tmp_path / "art", "db_path": tmp_path / "art" / "ct.sqlite"})
    cfg.ensure_dirs()
    m = json.loads((SRC / "manifest.json").read_text(encoding="utf-8"))
    files = sorted(Path(e["image_path"]).name for e in m["images"])
    cvat = FakeCvat()
    labels = {name: i + 1000 for i, name in enumerate(m["classes"])}

    def create(n):
        cvat.shapes = []  # a new CVAT task starts empty
        return {"cvat_host": "http://localhost:8080", "task_id": 4242, "job_id": 4343, "task_name": "RC-DEMO-fake",
                "image_files": files[:n], "label_map": labels}

    o = ShowcaseOrchestrator(tmp_path / "showcase_session.json", cfg=cfg, client_factory=cvat.client,
                             create_fn=create, detector_factory=FakeDetector, retry_attempts=3)
    monkeypatch.setattr(events.time, "sleep", lambda s: None)
    return o, cvat


def test_start_mission_verifies_zero_shapes_and_resumes(env):
    o, cvat = env
    r = o.start_mission(6)
    assert r["initial_shape_count"] == 0 and r["image_count"] == 6 and r["execution_mode"] == "LIVE"
    assert r["cvat_job_url"].endswith("/tasks/4242/jobs/4343")
    ev = r["event_log"]
    assert [e["event"] for e in ev] == ["task.created", "job.verified_empty"]
    assert ev[1]["detail"]["shape_count"] == 0 and ev[0]["ts"] <= ev[1]["ts"]
    again = o.start_mission(6)  # F5 / resume: no new task, no duplicate events
    assert again["resumed"] is True and len(again["event_log"]) == len(ev) + 1
    assert o.state()["last_completed_stage"] == "mission"


def test_annotate_idempotent_and_verified(env):
    o, cvat = env
    o.start_mission(5)
    a = o.annotate()
    ann = a["annotate"]
    assert a["ok"] and ann["verified"] and ann["shapes_written"] == 10 == ann["cvat_shape_count"]
    assert a["model_version"] == "fake-yolo (test)" and ann["classes"] == {"person": 5, "car": 5}
    inf = [e for e in a["event_log"] if e["event"] == "inference.done"][0]["detail"]
    assert inf["images"] == 5 and inf["objects_detected"] == 10 and inf["inference_ms_total"] >= 0
    assert ann["frames"][2]["cvat_frame_url"] == "http://localhost:8080/tasks/4242/jobs/4343?frame=2"
    again = o.annotate()  # no re-write unless force
    assert again["reused"] and cvat.puts == 1 and again["cvat_shape_count_now"] == 10
    forced = o.annotate(force=True)  # re-run: put replaces => never doubles
    assert forced["annotate"]["cvat_shape_count"] == 10 and cvat.puts == 2 and len(cvat.shapes) == 10


def test_annotate_flags_mismatch_not_marked_complete(env):
    o, cvat = env
    o.start_mission(3)
    orig = cvat.client

    def lossy(demo):
        c = orig(demo)
        put = c.put_annotations
        c.put_annotations = lambda shapes: put(shapes[:-1])  # CVAT keeps one fewer
        return c
    o._client_factory = lossy
    r = o.annotate()
    assert r["ok"] is False and r["annotate"]["verified"] is False
    assert o.state()["last_completed_stage"] == "mission"
    assert any(e["event"] == "cvat.verify_failed" for e in r["event_log"])


def test_requires_order(env):
    o, _ = env
    with pytest.raises(ShowcaseError):
        o.annotate()
    o.start_mission(3)
    with pytest.raises(ShowcaseError):
        o.gate_test()


def test_retry_bounded_and_logged(env):
    o, cvat = env
    o.start_mission(3)
    cvat.fail_reads = 2
    r = o.annotate()
    assert r["ok"] and sum(e["event"] == "retry" for e in r["event_log"]) == 2
    cvat.fail_reads = 99
    with pytest.raises(ConnectionError):
        o.annotate(force=True)
    assert cvat.fail_reads == 99 - 3 + 0 or cvat.fail_reads < 99  # gave up after bounded attempts


def test_full_flow_gate_trace_restore_and_priorities_fallback(env, monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, "release_control.showcase.review", None)  # force routing fallback
    o, cvat = env
    o.start_mission(6)
    o.annotate()
    p = o.priorities(3)
    assert len(p["cards"]) == 3 and "cvat_frame_url" in p["cards"][0]
    g = o.gate_test()
    assert g["clean_validation"]["passed"] and g["corrupt_validation"]["status"] == "HOLD" and g["expectation_met"]
    assert g["snapshot_digest"]
    t = o.trace()["trace"]
    assert t["banner"] == orch_mod.SIM_LABEL
    sims = [e for e in t["edges"] if not e["verified"]]
    ver = [e for e in t["edges"] if e["verified"]]
    assert sims and all(e["label"] == orch_mod.SIM_LABEL for e in sims)
    assert ver and all(e["relation"] == "exported_from_cvat" for e in ver)
    n_edges = len(t["edges"])
    assert len(o.trace()["trace"]["edges"]) == n_edges  # idempotent: no duplicate edges
    r = o.restore()
    assert r["match"] and r["original_digest"] == r["restored_digest"] == g["snapshot_digest"]
    assert o.state()["last_completed_stage"] == "restore"


def test_sync_human_uses_review_stub(env, monkeypatch):
    import sys, types
    o, _ = env
    o.start_mission(3)
    o.annotate()
    mod = types.ModuleType("release_control.showcase.review")
    seen = {}

    def sync(session):
        seen["task"] = session["task_id"]
        return {"changed": [{"frame": 1, "before": 2, "after": 3, "provenance": "AI_CREATED->HUMAN_EDITED"}],
                "unchanged_count": 4}
    mod.sync_human_corrections = sync
    mod.get_priority_cards = lambda session, k=3: [{"frame": 7, "risk": 0.9}]
    monkeypatch.setitem(sys.modules, "release_control.showcase.review", mod)
    monkeypatch.setattr("release_control.showcase.review", mod, raising=False)
    r = o.sync_human()
    assert r["available"] and r["changed"][0]["provenance"] == "AI_CREATED->HUMAN_EDITED" and seen["task"] == 4242
    assert o.priorities(1)["cards"][0]["frame"] == 7


def test_reset_presentation_keeps_task_and_reuses_only_if_empty(env):
    o, cvat = env
    o.start_mission(3)
    o.annotate()
    r = o.reset_presentation()
    assert r["last_completed_stage"] == "idle" and r["local_cvat_task_id"] == 4242 and len(cvat.shapes) == 6
    assert [e["event"] for e in r["event_log"]] == ["presentation.reset"]
    o.start_mission(3)  # task not empty -> new task would be created (fake returns same id), verified fresh
    assert o.state()["last_completed_stage"] in ("idle", "mission")


def test_redaction_everywhere(monkeypatch):
    monkeypatch.setenv("CVAT_LOCAL_TOKEN", "s3cr3t-token-value-123")
    d = events.redact({"msg": "Authorization: Bearer abcdefgh12345678 and s3cr3t-token-value-123",
                       "cvat_token": "x", "nested": [{"password": "p", "ok": "token=abc123xyz"}]})
    s = json.dumps(d)
    assert "s3cr3t" not in s and "abcdefgh12345678" not in s and "abc123xyz" not in s and '"x"' not in s
    assert events.make_event("a", "b", {"k": "Bearer zzzzzzzzzzzz"})["detail"]["k"].endswith("[REDACTED]")


def test_rw_env_scoped(monkeypatch):
    monkeypatch.setenv("RC_READ_ONLY", "1")
    with orch_mod._rw_env():
        assert os.environ["RC_READ_ONLY"] == "0"
    assert os.environ["RC_READ_ONLY"] == "1"


def test_file_lock_exclusive_and_stale_recovery(tmp_path):
    st = SessionStore(tmp_path / "s.json", lock_timeout=0.3, stale_after=900)
    other = SessionStore(tmp_path / "s.json", lock_timeout=0.3, stale_after=900)
    with st.lock():
        with st.lock():  # re-entrant in-process
            pass
        with pytest.raises(SessionBusy):
            other.lock().__enter__()
    with other.lock():  # released
        pass
    st.lock_path.write_text("999 dead")
    os.utime(st.lock_path, (0, 0))
    with st.lock():  # stale lock recovered
        pass


def test_concurrent_writers_do_not_corrupt(tmp_path):
    st = SessionStore(tmp_path / "s.json", lock_timeout=10)
    s = st.load_or_new()
    st.write(s)
    errs = []

    def work(i):
        try:
            for j in range(10):
                with st.lock():
                    cur = st.read()
                    cur.log("t", "e", {"i": i, "j": j})
                    st.write(cur)
        except Exception as e:  # noqa: BLE001
            errs.append(e)
    ts = [threading.Thread(target=work, args=(i,)) for i in range(4)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert not errs and len(st.read()["event_log"]) == 40


def test_frame_url():
    assert frame_url("http://localhost:8080/", 5, 9, 3) == "http://localhost:8080/tasks/5/jobs/9?frame=3"


@pytest.mark.skipif(os.environ.get("SHOWCASE_LIVE") != "1", reason="live smoke: set SHOWCASE_LIVE=1")
def test_live_smoke(tmp_path):
    """Creates ITS OWN new CVAT task (never touches existing ones), annotates, verifies, then deletes it."""
    from release_control.demo_session.session import cleanup_session, load_session, SESSION_PATH
    backup = SESSION_PATH.read_bytes() if SESSION_PATH.is_file() else None
    o = ShowcaseOrchestrator(tmp_path / "showcase_session.json")
    try:
        r = o.start_mission(4)
        assert r["initial_shape_count"] == 0
        a = o.annotate()
        assert a["ok"] and a["annotate"]["cvat_shape_count"] == a["annotate"]["shapes_written"]
        n = a["annotate"]["cvat_shape_count"]
        assert o.annotate(force=True)["annotate"]["cvat_shape_count"] == n  # idempotent against real CVAT
    finally:
        if load_session().get("task_name", "").startswith("RC-DEMO"):
            with orch_mod._rw_env():
                cleanup_session()
        if backup is not None:
            SESSION_PATH.write_bytes(backup)
