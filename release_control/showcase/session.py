"""ShowcaseSession: persistent JSON state + cross-process file lock + atomic writes."""
from __future__ import annotations

import json
import os
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

from .events import make_event, now_iso

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PATH = PROJECT_ROOT / "artifacts" / "release_control_demo" / "showcase_session.json"
STAGES = ["idle", "mission", "annotate", "sync", "gate", "trace", "restore"]
MODES = ("LIVE", "RECORDED", "SIMULATED")


class SessionBusy(RuntimeError):
    """Another stage holds the session lock past the timeout."""


class ShowcaseSession(dict):
    """Plain dict (JSON-serializable) with the contract fields and helpers."""

    @classmethod
    def new(cls) -> "ShowcaseSession":
        return cls(session_id=uuid.uuid4().hex[:12], local_cvat_task_id=None, local_cvat_job_id=None,
                   dataset_source=None, image_count=0, model_version=None, snapshot_digest=None,
                   last_completed_stage="idle", event_log=[], artifacts={}, execution_mode="LIVE",
                   created_at=now_iso())

    def log(self, stage: str, event: str, detail: dict | None = None, ts: str | None = None) -> dict:
        ev = make_event(stage, event, detail, ts)
        self["event_log"].append(ev)
        return ev

    def mark(self, stage: str) -> None:
        assert stage in STAGES, stage
        self["last_completed_stage"] = stage

    def reached(self, stage: str) -> bool:
        return STAGES.index(self.get("last_completed_stage", "idle")) >= STAGES.index(stage)

    def cvat_frame_url(self, frame: int, host: str = "http://localhost:8080") -> str:
        return frame_url(host, self["local_cvat_task_id"], self["local_cvat_job_id"], frame)

    def as_demo_session(self) -> dict:
        """Dict in the shape agent/* and review.py expect (cvat_host, task_id, job_id, image_files, label_map) + showcase fields."""
        d = dict(self.get("artifacts", {}).get("demo_session", {}))
        return {**dict(self), **d, "task_id": self["local_cvat_task_id"], "job_id": self["local_cvat_job_id"],
                "created_by": "release_control"}


def frame_url(host: str, task_id, job_id, frame: int) -> str:
    return f"{host.rstrip('/')}/tasks/{task_id}/jobs/{job_id}?frame={int(frame)}"


class SessionStore:
    """File-backed store. `lock()` is re-entrant in-process and exclusive across processes (O_EXCL lockfile)."""

    def __init__(self, path: Path | str | None = None, lock_timeout: float = 30.0, stale_after: float = 900.0):
        self.path = Path(path or DEFAULT_PATH)
        self.lock_path = self.path.with_suffix(self.path.suffix + ".lock")
        self.lock_timeout, self.stale_after = lock_timeout, stale_after
        self._tl = threading.local()
        self._thread_lock = threading.RLock()

    def exists(self) -> bool:
        return self.path.is_file()

    def read(self) -> ShowcaseSession | None:
        for _ in range(5):  # tolerate a reader racing os.replace on Windows
            try:
                return ShowcaseSession(json.loads(self.path.read_text(encoding="utf-8")))
            except FileNotFoundError:
                return None
            except (json.JSONDecodeError, PermissionError):
                time.sleep(0.05)
        return None

    def write(self, s: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(s, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        for i in range(10):
            try:
                os.replace(tmp, self.path)
                return
            except PermissionError:
                time.sleep(0.05 * (i + 1))
        os.replace(tmp, self.path)

    def load_or_new(self) -> ShowcaseSession:
        return self.read() or ShowcaseSession.new()

    @contextmanager
    def lock(self, timeout: float | None = None):
        with self._thread_lock:
            depth = getattr(self._tl, "depth", 0)
            if depth == 0:
                self._acquire(self.lock_timeout if timeout is None else timeout)
            self._tl.depth = depth + 1
            try:
                yield
            finally:
                self._tl.depth -= 1
                if self._tl.depth == 0:
                    try:
                        self.lock_path.unlink()
                    except FileNotFoundError:
                        pass

    def _acquire(self, timeout: float) -> None:
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.monotonic()
        while True:
            try:
                fd = os.open(str(self.lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, f"{os.getpid()} {now_iso()}".encode())
                os.close(fd)
                return
            except FileExistsError:
                try:
                    if time.time() - self.lock_path.stat().st_mtime > self.stale_after:
                        self.lock_path.unlink()  # crashed holder: recover
                        continue
                except FileNotFoundError:
                    continue
                if time.monotonic() - t0 > timeout:
                    raise SessionBusy(f"session dang bi khoa boi stage khac (>{timeout:.0f}s)")
                time.sleep(0.1)
