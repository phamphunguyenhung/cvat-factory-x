"""Presenter API for the Showcase UI. No approve/publish/ACK endpoints."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import HTMLResponse, Response

from release_control.showcase import evidence_view

try:  # Agent 1
    from release_control.showcase.orchestrator import ShowcaseOrchestrator
except Exception:  # pragma: no cover
    ShowcaseOrchestrator = None  # type: ignore[assignment,misc]
try:  # Agent 2
    from release_control.showcase import review
except Exception:  # pragma: no cover
    review = None  # type: ignore[assignment]

router = APIRouter(prefix="/api/showcase")

_STATIC = Path(__file__).resolve().parents[1] / "dashboard" / "static"
_lock = threading.Lock()
_orch: Any = None


def set_orchestrator(orch: Any) -> None:
    """Inject an orchestrator (tests / main agent)."""
    global _orch
    _orch = orch


def _get_orch() -> Any:
    global _orch
    if _orch is None:
        if ShowcaseOrchestrator is None:
            raise HTTPException(503, "Chưa sẵn sàng: orchestrator chưa được cài đặt.")
        _orch = ShowcaseOrchestrator()
    return _orch


def _call(name: str, *args: Any, **kwargs: Any) -> Any:
    orch = _get_orch()
    fn = getattr(orch, name, None)
    if fn is None:
        raise HTTPException(503, f"Chưa sẵn sàng: orchestrator thiếu {name}().")
    return fn(*args, **kwargs)


def _write(name: str, *args: Any, **kwargs: Any) -> Any:
    if not _lock.acquire(blocking=False):
        raise HTTPException(409, "Đang có một thao tác ghi khác chạy — đợi xong rồi thử lại.")
    try:
        return _call(name, *args, **kwargs)
    finally:
        _lock.release()


def _session() -> Any:
    return _call("state")


def _demo_session() -> Any:
    """Session dang CVAT demo {task_id, job_id, image_files, label_map} cho review.py (khong phai state cong khai)."""
    store = getattr(_get_orch(), "store", None)
    if store is None:  # orchestrator gia trong test
        return _session()
    try:
        return store.read().as_demo_session()
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(409, f"Chưa có mission đang chạy: {exc}")


def showcase_page() -> HTMLResponse:
    html = _STATIC / "showcase.html"
    if not html.is_file():
        raise HTTPException(503, "Chưa sẵn sàng: showcase.html chưa có.")
    return HTMLResponse(html.read_text(encoding="utf-8"))


@router.get("/state")
def state() -> Any:
    return _call("state")


@router.post("/mission/start")
def mission_start(n: int = Query(12, ge=1, le=250)) -> Any:
    return _write("start_mission", n)


@router.post("/ai/annotate")
def ai_annotate() -> Any:
    return _write("annotate")


@router.get("/review/cards")
def review_cards(k: int = Query(3, ge=1, le=10)) -> Any:
    if review is None or not hasattr(review, "get_priority_cards"):
        raise HTTPException(503, "Chưa sẵn sàng: review.py chưa có.")
    return {"cards": review.get_priority_cards(_demo_session(), k)}


@router.post("/review/sync")
def review_sync() -> Any:
    return _write("sync_human")


@router.post("/gate/test")
def gate_test() -> Any:
    return _write("gate_test")


@router.post("/trace")
def trace() -> Any:
    return _write("trace")


@router.post("/restore")
def restore() -> Any:
    return _write("restore")


@router.post("/reset")
def reset() -> Any:
    return _write("reset_presentation")


@router.get("/image/{frame}")
def image(frame: int, mode: str = "raw") -> Response:
    if mode not in ("raw", "ai", "reviewed", "diff"):
        raise HTTPException(400, "mode phải là raw|ai|reviewed|diff")
    if review is None or not hasattr(review, "render_frame"):
        raise HTTPException(503, "Chưa sẵn sàng: review.py chưa có.")
    try:
        png = review.render_frame(_demo_session(), frame, mode)
    except (FileNotFoundError, KeyError, IndexError) as exc:
        raise HTTPException(404, f"Không có frame {frame}: {exc}")
    return Response(png, media_type="image/png")


@router.get("/evidence")
def evidence() -> Any:
    s = _session()
    return {
        "gate": evidence_view.gate_evidence(s),
        "restore": evidence_view.restore_evidence(s),
    }


@router.get("/evidence/image/{kind}")
def evidence_image(kind: str) -> Response:
    png = evidence_view.render_evidence_image(_session(), kind)
    if png is None:
        raise HTTPException(404, "Chưa có ảnh bằng chứng thật.")
    return Response(png, media_type="image/png")


@router.get("/notes/{moment}")
def notes(moment: str) -> Any:
    s = _session()
    fn = getattr(_get_orch(), "notes", None)
    if fn is not None:
        return fn(moment)
    return {
        "moment": moment,
        "note": f"Giai đoạn '{moment}' — số liệu lấy từ phiên thật "
        f"(chế độ {s.get('execution_mode') if isinstance(s, dict) else 'N/A'}).",
    }


@router.get("/asset/{name}")
def asset(name: str) -> Response:
    if name not in ("showcase.css", "showcase.js"):
        raise HTTPException(404, "asset không tồn tại")
    p = _STATIC / name
    if not p.is_file():
        raise HTTPException(503, f"Chưa sẵn sàng: {name} chưa có.")
    mt = "text/css" if name.endswith(".css") else "application/javascript"
    return Response(p.read_text(encoding="utf-8"), media_type=mt)
