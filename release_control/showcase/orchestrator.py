"""ShowcaseOrchestrator: drives the real CVAT-local flow stage by stage for the presenter UI.

Every method returns a JSON-serializable dict. Numbers/timestamps come from things that actually ran
(API reads, detector calls, validators). Writes to CVAT go only through CvatDemoClient (write-guard).
Stages are idempotent and resumable: state lives in showcase_session.json.
"""
from __future__ import annotations

import hashlib
import os
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable

from .events import redact, redact_text, with_retry
from .session import STAGES, SessionStore, ShowcaseSession, frame_url

SIM_LABEL = "SIMULATED — DEMONSTRATION ONLY"
DATASET_SOURCE = "demo/coco128_clean"
DEFAULT_HOST = "http://localhost:8080"


class ShowcaseError(RuntimeError):
    pass


class TimedDetector:
    """Wraps a detector and records real per-image inference time and outputs."""

    def __init__(self, inner):
        self.inner = inner
        self.model_version = getattr(inner, "model_version", "unknown")
        self.simulated = bool(getattr(inner, "simulated", False))
        self.reset()

    def reset(self) -> None:
        self.calls: list[dict] = []

    def detect(self, image):
        t0 = time.perf_counter()
        out = self.inner.detect(image)
        ms = (time.perf_counter() - t0) * 1000
        self.calls.append({"image": Path(str(image)).name, "ms": round(ms, 2), "n": len(out),
                           "classes": Counter(d["label"] for d in out)})
        return out


@contextmanager
def _rw_env():
    """RC_READ_ONLY=0 only for the duration of a write in this process; previous value restored."""
    old = os.environ.get("RC_READ_ONLY")
    os.environ["RC_READ_ONLY"] = "0"
    try:
        yield
    finally:
        if old is None:
            os.environ.pop("RC_READ_ONLY", None)
        else:
            os.environ["RC_READ_ONLY"] = old


def _shapes_of(payload) -> list[dict]:
    return list(payload.get("shapes") or []) if isinstance(payload, dict) else list(payload or [])


class ShowcaseOrchestrator:
    def __init__(self, store_path=None, *, cfg=None, client_factory: Callable | None = None,
                 create_fn: Callable | None = None, detector_factory: Callable | None = None,
                 lock_timeout: float = 30.0, retry_attempts: int = 3, retry_deadline: float = 60.0):
        self.store = SessionStore(store_path, lock_timeout=lock_timeout)
        self._cfg = cfg
        self._client_factory = client_factory
        self._create_fn = create_fn
        self._detector_factory = detector_factory
        self._attempts, self._deadline = retry_attempts, retry_deadline

    # ------------------------------------------------------------------ plumbing
    def cfg(self):
        if self._cfg is None:
            from release_control.cli_live import _config
            self._cfg = _config()
        return self._cfg

    def _client(self, demo: dict):
        if self._client_factory:
            return self._client_factory(demo)
        from release_control.demo_session.session import CvatDemoClient
        return CvatDemoClient(demo)

    def _retry(self, s: ShowcaseSession | None, stage: str, fn: Callable):
        def note(i, exc):
            if s is not None:
                s.log(stage, "retry", {"attempt": i, "error": redact_text(str(exc))[:200]})
        return with_retry(fn, attempts=self._attempts, deadline_s=self._deadline, on_retry=note)

    def _read_shapes(self, s: ShowcaseSession, client, stage: str) -> list[dict]:
        return _shapes_of(self._retry(s, stage, client.get_job_annotations))

    def _audit(self, action: str, s: ShowcaseSession, outputs: dict) -> None:
        try:
            from release_control.cli_live import _audit
            _audit(self.cfg(), f"showcase.{action}", f"task:{s['local_cvat_task_id']}", outputs=redact(outputs))
        except Exception:  # noqa: BLE001 - audit must never break the flow
            pass

    def _save(self, s: ShowcaseSession) -> None:
        self.store.write(s)

    def _require(self, s: ShowcaseSession | None, stage: str) -> ShowcaseSession:
        if s is None or not s.get("local_cvat_task_id"):
            raise ShowcaseError("Chua co mission: goi start_mission() truoc.")
        if not s.reached(stage):
            raise ShowcaseError(f"Can hoan thanh buoc '{stage}' truoc (hien tai: {s['last_completed_stage']}).")
        return s

    def _host(self, s: ShowcaseSession) -> str:
        return s.get("artifacts", {}).get("demo_session", {}).get("cvat_host", DEFAULT_HOST)

    def _public(self, s: ShowcaseSession, **extra) -> dict:
        d = dict(s)
        d["execution_mode_label"] = {"LIVE": "LIVE (CVAT local that)", "RECORDED": "RECORDED (phat lai)",
                                     "SIMULATED": f"SIMULATED ({SIM_LABEL})"}[s["execution_mode"]]
        d["stages"] = STAGES
        if s.get("local_cvat_task_id"):
            h = self._host(s)
            d["cvat_job_url"] = f"{h}/tasks/{s['local_cvat_task_id']}/jobs/{s['local_cvat_job_id']}"
        return redact({**d, **extra})

    # ------------------------------------------------------------------ stages
    def start_mission(self, n: int = 12) -> dict:
        with self.store.lock():
            s = self.store.load_or_new()
            existing = bool(s.get("local_cvat_task_id"))
            if existing:
                demo = s["artifacts"].get("demo_session", {})
                demo = {**demo, "task_id": s["local_cvat_task_id"], "job_id": s["local_cvat_job_id"],
                        "created_by": "release_control"}
                try:
                    count = len(self._read_shapes(s, self._client(demo), "mission"))
                except Exception as exc:  # noqa: BLE001
                    if "HTTP 404" not in str(exc):
                        raise
                    s.log("mission", "task.missing", {"task_id": s["local_cvat_task_id"], "error": str(exc)[:200]})
                    existing = False
                else:
                    if s.reached("mission") and s["last_completed_stage"] != "idle":
                        s.log("mission", "mission.resumed", {"task_id": s["local_cvat_task_id"], "shape_count_now": count})
                        self._save(s)
                        return self._public(s, resumed=True, shape_count_now=count)
                    if count == 0:  # after reset_presentation: reuse an empty task
                        s.log("mission", "job.verified_empty", {"task_id": s["local_cvat_task_id"], "shape_count": count})
                        s["artifacts"]["initial_shape_count"] = count
                        s.mark("mission")
                        self._save(s)
                        return self._public(s, resumed=True, shape_count_now=count)
                    s.log("mission", "task.not_empty_new_task_needed", {"shape_count": count})
            t0 = time.perf_counter()
            create = self._create_fn
            if create is None:
                from release_control.demo_session.session import create_session
                create = create_session
            with _rw_env():
                demo = create(n)
            dur = (time.perf_counter() - t0) * 1000
            fresh = ShowcaseSession.new()  # new task => new session id
            fresh.update(local_cvat_task_id=demo["task_id"], local_cvat_job_id=demo["job_id"],
                         dataset_source=DATASET_SOURCE, image_count=len(demo["image_files"]), execution_mode="LIVE")
            fresh["artifacts"]["demo_session"] = {k: demo.get(k) for k in
                                                   ("cvat_host", "task_name", "image_files", "label_map")}
            fresh.log("mission", "task.created", {"task_id": demo["task_id"], "job_id": demo["job_id"],
                                                   "task_name": demo.get("task_name"),
                                                   "images_uploaded": len(demo["image_files"]),
                                                   "duration_ms": round(dur, 1)})
            self._save(fresh)
            s = fresh
            count = len(self._read_shapes(s, self._client(s.as_demo_session()), "mission"))
            s["artifacts"]["initial_shape_count"] = count
            s.log("mission", "job.verified_empty" if count == 0 else "job.not_empty",
                  {"source": "CVAT API /jobs/<id>/annotations", "shape_count": count})
            if count != 0:
                self._save(s)
                raise ShowcaseError(f"Job moi khong rong ({count} shape): khong the bat dau mission sach.")
            s.mark("mission")
            self._save(s)
            self._audit("start_mission", s, {"task_id": s["local_cvat_task_id"], "initial_shape_count": count})
            return self._public(s, resumed=False, initial_shape_count=count)

    def annotate(self, force: bool = False) -> dict:
        with self.store.lock():
            s = self._require(self.store.read(), "mission")
            demo = s.as_demo_session()
            client = self._client(demo)
            if s.reached("annotate") and not force:
                now = self._read_shapes(s, client, "annotate")
                self._save(s)
                return self._public(s, reused=True, ok=True, annotate=s["artifacts"].get("annotate"),
                                    cvat_shape_count_now=len(now))
            from release_control.agent.prelabel import CHECKPOINT_CANDIDATES, load_detector, run_prelabel
            t0 = time.perf_counter()
            inner = self._detector_factory() if self._detector_factory else load_detector()
            load_ms = (time.perf_counter() - t0) * 1000
            det = TimedDetector(inner)
            ckpt = self._checkpoint_info(det.model_version, CHECKPOINT_CANDIDATES)
            s.log("annotate", "model.loaded", {"model_version": det.model_version, "checkpoint": ckpt,
                                               "simulated": det.simulated, "load_ms": round(load_ms, 1)})
            self._save(s)

            def go():
                det.reset()
                with _rw_env():
                    return run_prelabel(demo, client=client, detector=det)
            t1 = time.perf_counter()
            result = self._retry(s, "annotate", go)
            total_ms = (time.perf_counter() - t1) * 1000
            infer_ms = sum(c["ms"] for c in det.calls)
            raw_classes = Counter()
            for c in det.calls:
                raw_classes.update(c["classes"])
            s.log("annotate", "inference.done", {
                "images": len(det.calls), "objects_detected": sum(c["n"] for c in det.calls),
                "inference_ms_total": round(infer_ms, 1),
                "inference_ms_per_image": round(infer_ms / max(1, len(det.calls)), 1),
                "per_image_ms": [{"image": c["image"], "ms": c["ms"], "n": c["n"]} for c in det.calls],
                "classes_detected": dict(raw_classes), "simulated": det.simulated})
            shapes = self._read_shapes(s, client, "annotate")
            by_id = {v: k for k, v in (demo.get("label_map") or {}).items()}
            cvat_classes = Counter(by_id.get(sh.get("label_id"), str(sh.get("label_id"))) for sh in shapes)
            per_frame = Counter(int(sh.get("frame", 0)) for sh in shapes)
            expected = result["shapes_written"]
            verified = len(shapes) == expected
            host = self._host(s)
            ann = {"model_version": result["model_version"], "checkpoint": ckpt, "simulated": result["simulated"],
                   "shapes_written": expected, "cvat_shape_count": len(shapes), "verified": verified,
                   "verified_via": "CVAT API GET /jobs/<id>/annotations after write",
                   "classes": dict(cvat_classes), "images": s["image_count"],
                   "inference_ms_total": round(infer_ms, 1), "wall_ms_total": round(total_ms, 1),
                   "source": result.get("source"),
                   "frames": [{"frame": f, "n_objects": per_frame.get(f, 0),
                               "cvat_frame_url": frame_url(host, s["local_cvat_task_id"], s["local_cvat_job_id"], f)}
                              for f in range(s["image_count"])]}
            s.log("annotate", "cvat.written" if verified else "cvat.verify_failed",
                  {"shapes_written": expected, "cvat_shape_count": len(shapes), "classes_in_cvat": dict(cvat_classes)})
            s["model_version"] = result["model_version"]
            s["execution_mode"] = "SIMULATED" if result["simulated"] else "LIVE"
            s["artifacts"]["annotate"] = ann
            if verified:
                s.mark("annotate")
            self._save(s)
            self._audit("annotate", s, {k: ann[k] for k in ("model_version", "shapes_written", "cvat_shape_count", "verified")})
            return self._public(s, ok=verified, reused=False, annotate=ann)

    @staticmethod
    def _checkpoint_info(model_version: str, candidates) -> dict | None:
        stem = str(model_version).split(" ")[0]
        for c in candidates:
            if Path(c).stem == stem and Path(c).is_file():
                h = hashlib.sha256()
                with Path(c).open("rb") as fh:
                    for chunk in iter(lambda: fh.read(1 << 20), b""):
                        h.update(chunk)
                return {"file": Path(c).name, "sha256": h.hexdigest(), "size_bytes": Path(c).stat().st_size}
        return None

    def priorities(self, k: int = 3) -> dict:
        with self.store.lock():
            s = self._require(self.store.read(), "annotate")
            demo = s.as_demo_session()
            try:
                from release_control.showcase.review import get_priority_cards
                cards = get_priority_cards(demo, k=k)
                source = "review.get_priority_cards"
            except ImportError:
                from release_control.agent.routing import route
                q = self._retry(s, "priorities", lambda: route(demo, client=self._client(demo)))["queue"][:k]
                host = self._host(s)
                cards = [{"frame": it["frame"], "risk": it["risk"], "reasons": it["reasons"], "confidence": None,
                          "review_status": "pending", "thumb_url": None,
                          "cvat_frame_url": frame_url(host, s["local_cvat_task_id"], s["local_cvat_job_id"], it["frame"])}
                         for it in q]
                source = "agent.routing.route (review.py chua co)"
            s.log("priorities", "priorities.computed", {"source": source, "frames": [c["frame"] for c in cards]})
            self._save(s)
            return self._public(s, cards=redact(cards), source=source, note="risk = routing priority, NOT accuracy")

    def sync_human(self) -> dict:
        with self.store.lock():
            s = self._require(self.store.read(), "annotate")
            try:
                from release_control.showcase.review import sync_human_corrections
            except ImportError as exc:
                return self._public(s, available=False, error=f"review.py chua san sang: {exc}")
            res = sync_human_corrections(s.as_demo_session())
            changed = res.get("changed", [])
            s.log("sync", "human.synced", {"changed": len(changed), "unchanged_count": res.get("unchanged_count"),
                                           "frames": [c.get("frame") for c in changed]})
            s["artifacts"]["sync"] = {"changed": len(changed), "unchanged_count": res.get("unchanged_count")}
            s.mark("sync")
            self._save(s)
            return self._public(s, available=True, **redact(res))

    def gate_test(self) -> dict:
        with self.store.lock():
            s = self._require(self.store.read(), "annotate")
            from release_control import cli_live
            cfg, demo = self.cfg(), s.as_demo_session()
            client = self._client(demo)
            t0 = time.perf_counter()
            st = self._retry(s, "gate", lambda: cli_live.do_pull(demo, cfg, client=client))
            s["snapshot_digest"] = st["snapshot_id"]
            s.log("gate", "gate.pulled", {"images": st["n_images"], "boxes": st["n_boxes"],
                                          "snapshot_digest": st["snapshot_id"], "duration_ms": round((time.perf_counter() - t0) * 1000, 1)})
            clean = cli_live.do_validate(cfg)
            s.log("gate", "gate.clean_validated", {"passed": clean["passed"], "status": clean["status"]})
            t1 = time.perf_counter()
            bad = cli_live.do_inject(cfg)
            s.log("gate", "gate.fault_injected", {"faults": bad["faults"], "status": bad["status"],
                                                   "local_copy_only": True, "evidence_count": len(bad["evidence"]),
                                                   "duration_ms": round((time.perf_counter() - t1) * 1000, 1)})
            s["artifacts"]["gate"] = self._gate_artifact(clean, bad, st)
            view, view_err = self._view("gate_evidence", s)
            s.mark("gate")
            self._save(s)
            self._audit("gate_test", s, {"clean": clean["status"], "corrupt": bad["status"]})
            return self._public(s, clean_validation=clean, corrupt_validation={k: bad[k] for k in ("faults", "status", "parse_ok", "evidence", "severity")},
                                expectation_met=bool(clean["passed"] and bad["status"] == "HOLD"),
                                evidence_view=redact(view), evidence_view_error=view_err,
                                note="dataset kiem thu la nhan nhap cua AI + nguoi sua, KHONG phai ground truth da duyet")

    @staticmethod
    def _gate_artifact(clean: dict, bad: dict, st: dict) -> dict:
        """Bang chung gate THAT: lay tu ket qua validator + bo dataset goc/ban sao loi (khong dung gia tri tu bia)."""
        import json as _json
        from pathlib import Path as _P

        art: dict = {"clean_passed": clean["passed"], "corrupt_status": bad["status"], "faults": bad["faults"],
                     "local_copy_only": True, "parse_ok": bad.get("parse_ok")}
        ev = next((e for e in bad.get("evidence", []) if e.get("fault_type") in ("T6", "T5")), None) \
            or next(iter(bad.get("evidence", [])), None)
        if not ev:
            return art
        src, dst = _P(st["dataset_dir"]), _P(bad["corrupt_dir"])
        try:
            manifest = _json.loads((src / "manifest.json").read_text(encoding="utf-8"))
            entry = next((e for e in manifest["images"] if str(e.get("image_id")) == str(ev.get("image_id"))), None)
            classes = manifest.get("classes") or []
        except Exception:  # noqa: BLE001
            entry, classes = None, []
        if entry:
            art["original_path"] = str(src / entry["image_path"])
            art["corrupted_path"] = str(dst / entry["image_path"])
            art["original_label"] = str(src / entry["label_path"])
            art["corrupted_label"] = str(dst / entry["label_path"])
        art["classes"] = classes
        sev = ev.get("severity")
        art.update({
            "rule": ev.get("code"), "frame": ev.get("image_id"),
            "expected": "nhan/box khop ban reference (snapshot truoc khi tiem loi) va contract taxonomy",
            "observed": ev.get("message"),
            "evidence_source": f"validator.{ev.get('fault_type')} tren {ev.get('file_path')} doi chieu reference snapshot",
            "decision": bad["status"],
            "reason": (f"file van parse duoc nhung validator bao {sev}; khong du bang chung doc lap de khang dinh nhan sai "
                       f"=> can nguoi review, release bi {bad['status']} theo policy"),
            "rows": [{k: e.get(k) for k in ("code", "severity", "image_id", "file_path", "message")}
                     for e in bad.get("evidence", [])]})
        return art

    def _view(self, fn: str, s: ShowcaseSession):
        try:
            from release_control.showcase import evidence_view
            return getattr(evidence_view, fn)(s.as_demo_session()), None
        except ImportError as exc:
            return None, f"evidence_view.py chua san sang: {exc}"
        except Exception as exc:  # noqa: BLE001 - display data only; never break the stage
            return None, f"evidence_view loi: {redact_text(str(exc))[:200]}"

    def trace(self) -> dict:
        with self.store.lock():
            s = self._require(self.store.read(), "gate")
            from release_control.cli import _make_gate_objs
            from release_control.cli_live import _load_state
            cfg = self.cfg()
            st = _load_state(cfg)
            snap = st["snapshot_id"]
            _, _, lt, _, impact, _ = _make_gate_objs(cfg)
            tr = s["artifacts"].setdefault("trace", {})
            if tr.get("recorded_for") != snap:
                pull_ev = [e for e in s["event_log"] if e["event"] == "gate.pulled"
                           and e["detail"].get("snapshot_digest") == snap]
                lt.record_edge(source_type="cvat_job", source_id=f"cvat-job:{s['local_cvat_job_id']}",
                               target_type="snapshot", target_id=snap, relation="exported_from_cvat",
                               evidence_status="verified" if pull_ev else "unverified",
                               metadata={"backed_by_event_ts": pull_ev[-1]["ts"] if pull_ev else None})
                lt.record_edge(source_type="snapshot", source_id=snap, target_type="model", target_id="model:demo_detector",
                               relation="trained_into", evidence_status="unverified",
                               metadata={"simulated": True, "label": SIM_LABEL,
                                         "note": "run huan luyen gia lap de minh hoa blast radius; khong co lan train that"})
                tr["recorded_for"] = snap
                s.log("trace", "lineage.edges_recorded", {"verified": 1 if pull_ev else 0, "simulated": 1})
            br = impact.get_blast_radius(st["manifest_sha256"], include_unverified=True)
            back = impact.trace_backward(snap, include_unverified=True)
            edges: dict[str, dict] = {}
            for e in br["graph"]["edges"]:
                edges[e["id"]] = {"id": e["id"], "source": e["source"], "target": e["target"],
                                  "relation": e["relation"], "evidence_status": e["evidence_status"]}
            for e in back["edges"]:
                edges.setdefault(e["edge_id"], {"id": e["edge_id"], "source": e["source_id"], "target": e["target_id"],
                                                "relation": e["relation"], "evidence_status": e["evidence_status"]})
            backed = {e["detail"].get("snapshot_digest") for e in s["event_log"] if e["event"] == "gate.pulled"}
            out_edges = []
            for e in edges.values():
                ok = e["evidence_status"] == "verified" and (e["target"] in backed or e["source"] in backed)
                out_edges.append({**e, "verified": ok, "label": "VERIFIED (co event that)" if ok else SIM_LABEL})
            sim_runs = br["training_runs"]["simulated_demo"]
            res = {"edges": out_edges, "verified_count": sum(e["verified"] for e in out_edges),
                   "simulated_count": sum(not e["verified"] for e in out_edges),
                   "snapshots": len(br["snapshots"]), "releases": len(br["releases"]),
                   "models": br["models"],
                   "training_runs": {"actual_mlflow": len(br["training_runs"]["actual_mlflow"]),
                                     "simulated": len(sim_runs) + sum(1 for e in out_edges if e["relation"] == "trained_into"),
                                     "label_for_simulated": SIM_LABEL}}
            if res["simulated_count"]:
                res["banner"] = SIM_LABEL
            s.log("trace", "lineage.traced", {"edges": len(out_edges), "verified": res["verified_count"],
                                              "simulated": res["simulated_count"]})
            s.mark("trace")
            self._save(s)
            self._audit("trace", s, {k: res[k] for k in ("verified_count", "simulated_count")})
            return self._public(s, trace=res)

    def restore(self) -> dict:
        with self.store.lock():
            s = self._require(self.store.read(), "gate")
            from release_control import cli_live
            from release_control.versions import SnapshotManager
            cfg = self.cfg()
            st = cli_live._load_state(cfg)
            t0 = time.perf_counter()
            rs = cli_live.do_restore(cfg)
            original = st["snapshot_id"]
            restored, _ = SnapshotManager.compute_directory_digest(rs["restored_dir"])
            match = restored == original
            s.log("restore", "restore.done", {"original_digest": original, "restored_digest": restored,
                                              "match": match, "validate_status": rs["status"],
                                              "duration_ms": round((time.perf_counter() - t0) * 1000, 1)})
            gate_art = s["artifacts"].get("gate") or {}
            s["artifacts"]["restore"] = {
                "match": match, "original_digest": original, "restored_digest": restored,
                "before": {"state": "bản sao lỗi (local)", "status": gate_art.get("corrupt_status")},
                "after": {"state": "snapshot sạch đã khôi phục", "status": rs["status"]}}
            view, view_err = self._view("restore_evidence", s)
            s.mark("restore")
            self._save(s)
            self._audit("restore", s, {"match": match, "status": rs["status"]})
            return self._public(s, original_digest=original, restored_digest=restored, match=match,
                                validation={k: rs[k] for k in ("passed", "status", "severity")},
                                evidence_view=redact(view), evidence_view_error=view_err,
                                note="Khong publish/ACK; can approver that qua cli release.")

    # ------------------------------------------------------------------ state
    def state(self) -> dict:
        s = self.store.read()
        if s is None:
            return {"exists": False, "last_completed_stage": "idle", "stages": STAGES, "event_log": [],
                    "execution_mode": "LIVE", "execution_mode_label": "LIVE (chua bat dau)"}
        return self._public(s, exists=True)

    def reset_presentation(self) -> dict:
        """Clear presentation state (log/stages). Keeps the CVAT task and the session file; never deletes or writes CVAT."""
        with self.store.lock():
            s = self.store.load_or_new()
            keep = {"demo_session": s["artifacts"].get("demo_session")} if s.get("artifacts", {}).get("demo_session") else {}
            s.update(event_log=[], artifacts=keep, last_completed_stage="idle", model_version=None,
                     snapshot_digest=None, execution_mode="LIVE")
            s.log("reset", "presentation.reset", {"cvat_task_kept": s.get("local_cvat_task_id")})
            self._save(s)
            return self._public(s, reset=True)
