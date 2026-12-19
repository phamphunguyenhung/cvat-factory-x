"""Review experience: priority cards, human-correction sync, frame rendering.

Honesty rules
- `confidence` = model confidence from prelabel_meta.json (None when unknown).
- `review_status` is separate: 'reviewed' ONLY if a real human edit was detected
  by sync_human_corrections; otherwise 'unreviewed'. It is not derived from risk.
- `provenance` is per box: AI_CREATED | AI_CREATED->HUMAN_EDITED |
  AI_CREATED->HUMAN_REMOVED | HUMAN_CREATED. Human boxes never get confidence=0.
- risk is a routing priority only, NOT evidence of accuracy.
"""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

from release_control.agent import prelabel as _pl
from release_control.agent.routing import _iou, route

PROVENANCE_PATH = _pl.META_PATH.parent / "provenance.json"
TOL_PX = 0.51   # coordinate tolerance (CVAT/rounding) before a box counts as moved
IOU_MATCH = 0.5
MODES = ("raw", "ai", "reviewed", "diff")
KEPT, MOVED, RELABELLED, ADDED, REMOVED = "kept", "moved", "relabelled", "added", "removed"


# ---------------------------------------------------------------- helpers
def _client(session, client):
    if client is not None:
        return client
    from release_control.demo_session.session import CvatDemoClient
    return CvatDemoClient()


def _read_meta() -> list[dict]:
    try:
        return json.loads(Path(_pl.META_PATH).read_text(encoding="utf-8")).get("shapes", [])
    except Exception:
        return []


def _current_boxes(session, client) -> dict[int, list[dict]]:
    data = client.get_job_annotations()
    shapes = data.get("shapes", []) if isinstance(data, dict) else data
    inv = {v: k for k, v in (session.get("label_map") or {}).items()}
    out: dict[int, list[dict]] = {}
    for s in shapes:
        if s.get("type", "rectangle") != "rectangle" or s.get("outside"):
            continue
        label = s.get("label") or inv.get(s.get("label_id"), str(s.get("label_id")))
        out.setdefault(int(s.get("frame", 0)), []).append(
            {"points": [float(v) for v in s["points"]], "label": label})
    return out


def _ai_boxes() -> dict[int, list[dict]]:
    out: dict[int, list[dict]] = {}
    for m in _read_meta():
        out.setdefault(int(m["frame"]), []).append(
            {"points": [float(v) for v in m["points"]], "label": m["label"],
             "confidence": m.get("confidence")})
    return out


def _diff_frame(ai: list[dict], cur: list[dict]) -> list[dict]:
    """Greedy IoU matching. Returns entries {change, before, after}."""
    pairs = sorted(((_iou(a["points"], c["points"]), i, j)
                    for i, a in enumerate(ai) for j, c in enumerate(cur)), reverse=True)
    ma, mc, res = {}, set(), []
    for iou, i, j in pairs:
        if iou < IOU_MATCH:
            break
        if i in ma or j in mc:
            continue
        ma[i] = j
        mc.add(j)
    for i, a in enumerate(ai):
        if i not in ma:
            res.append({"change": REMOVED, "before": a, "after": None})
            continue
        c = cur[ma[i]]
        moved = any(abs(x - y) > TOL_PX for x, y in zip(a["points"], c["points"]))
        relab = a["label"] != c["label"]
        kind = RELABELLED if relab else (MOVED if moved else KEPT)
        res.append({"change": kind, "moved": moved, "before": a, "after": c})
    for j, c in enumerate(cur):
        if j not in mc:
            res.append({"change": ADDED, "before": None, "after": c})
    return res


_PROV = {KEPT: "AI_CREATED", MOVED: "AI_CREATED->HUMAN_EDITED", RELABELLED: "AI_CREATED->HUMAN_EDITED",
         REMOVED: "AI_CREATED->HUMAN_REMOVED", ADDED: "HUMAN_CREATED"}


def _read_prov() -> dict:
    try:
        return json.loads(PROVENANCE_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _strip_conf(b):
    return None if b is None else {"points": b["points"], "label": b["label"]}


# ---------------------------------------------------------------- (2) sync
def sync_human_corrections(session: dict, client=None) -> dict:
    """Diff current CVAT annotations against the AI snapshot; write provenance.json.

    Idempotent: provenance is recomputed from (snapshot, current) each call.
    Read-only on CVAT.
    """
    ai = _ai_boxes()
    if not ai:
        raise ValueError("Khong co snapshot prelabel (prelabel_meta.json) de so sanh")
    cur = _current_boxes(session, _client(session, client))
    n_frames = len(session.get("image_files") or []) or (max([*ai, *cur], default=-1) + 1)
    changed, frames_prov, unchanged = [], {}, 0
    for frame in range(n_frames):
        diff = _diff_frame(ai.get(frame, []), cur.get(frame, []))
        dirty = [d for d in diff if d["change"] != KEPT]
        boxes = []
        for d in diff:
            b = d["after"] or d["before"]
            boxes.append({"points": b["points"], "label": b["label"], "change": d["change"],
                          "provenance": _PROV[d["change"]]})
        if not dirty:
            unchanged += 1
            if boxes:
                frames_prov[str(frame)] = {"review_status": "unreviewed", "boxes": boxes}
            continue
        frames_prov[str(frame)] = {"review_status": "reviewed", "boxes": boxes}
        for d in dirty:
            changed.append({"frame": frame, "change": d["change"],
                            "before": _strip_conf(d["before"]), "after": _strip_conf(d["after"]),
                            "provenance": _PROV[d["change"]]})
    PROVENANCE_PATH.parent.mkdir(parents=True, exist_ok=True)
    PROVENANCE_PATH.write_text(json.dumps(
        {"job_id": session.get("job_id") or session.get("local_cvat_job_id"),
         "frames": frames_prov,
         "note": "reviewed only when a real human edit was detected; no edit != verified"},
        indent=1, ensure_ascii=False), encoding="utf-8")
    return {"changed": changed, "unchanged_count": unchanged,
            "reviewed_frames": sorted(int(f) for f, v in frames_prov.items()
                                      if v["review_status"] == "reviewed")}


# ---------------------------------------------------------------- (1) cards
def _frame_url(session: dict, frame: int) -> str:
    host = session.get("cvat_host") or "http://localhost:8080"
    task = session.get("task_id") or session.get("local_cvat_task_id")
    job = session.get("job_id") or session.get("local_cvat_job_id")
    return f"{host.rstrip('/')}/tasks/{task}/jobs/{job}?frame={frame}"


def get_priority_cards(session: dict, k: int = 3, client=None) -> list[dict]:
    routed = route(session, client=client)
    ai = _ai_boxes()
    reviewed = {int(f) for f, v in _read_prov().get("frames", {}).items()
                if v.get("review_status") == "reviewed"}
    cards = []
    for it in routed["queue"][:k]:
        f = it["frame"]
        confs = [b["confidence"] for b in ai.get(f, []) if b.get("confidence") is not None]
        cards.append({"frame": f, "risk": it["risk"], "reasons": it["reasons"],
                      "confidence": min(confs) if confs else None,
                      "review_status": "reviewed" if f in reviewed else "unreviewed",
                      "thumb_url": f"/api/showcase/image/{f}?mode=raw",
                      "cvat_frame_url": _frame_url(session, f)})
    return cards


# ---------------------------------------------------------------- (3) render
def _color(label: str):
    h = hashlib.md5(label.encode()).digest()
    return tuple(60 + h[i] % 170 for i in range(3))


def render_frame(session: dict, frame: int, mode: str = "raw", client=None) -> bytes:
    from PIL import Image, ImageDraw, ImageFont
    if mode not in MODES:
        raise ValueError(f"mode phai thuoc {MODES}")
    files = session.get("image_files") or []
    if not 0 <= frame < len(files):
        raise IndexError(f"frame {frame} ngoai pham vi 0..{len(files) - 1}")
    img = Image.open(_pl.resolve_image(files[frame])).convert("RGB")
    d, font = ImageDraw.Draw(img), ImageFont.load_default()

    def box(pts, color, text=None, width=3):
        d.rectangle(pts, outline=color, width=width)
        if text:
            x, y = pts[0], max(0, pts[1] - 11)
            tb = d.textbbox((x, y), text, font=font)
            d.rectangle(tb, fill=color)
            d.text((x, y), text, fill=(255, 255, 255), font=font)

    if mode == "ai":
        for b in _ai_boxes().get(frame, []):
            c = b.get("confidence")
            box(b["points"], _color(b["label"]), f"{b['label']} {c:.2f}" if c is not None else b["label"])
    elif mode == "reviewed":
        for b in _current_boxes(session, _client(session, client)).get(frame, []):
            box(b["points"], _color(b["label"]), b["label"])
    elif mode == "diff":
        cur = _current_boxes(session, _client(session, client)).get(frame, [])
        green, orange, red, cyan = (40, 180, 70), (255, 140, 0), (220, 40, 40), (0, 200, 220)
        for e in _diff_frame(_ai_boxes().get(frame, []), cur):
            ch = e["change"]
            if ch == KEPT:
                box(e["after"]["points"], green, e["after"]["label"])
            elif ch in (MOVED, RELABELLED):
                box(e["before"]["points"], (170, 170, 170), None, 1)  # AI original, thin grey
                box(e["after"]["points"], orange, f"{ch}: {e['after']['label']}")
            elif ch == REMOVED:
                box(e["before"]["points"], red, f"removed: {e['before']['label']}")
            else:
                box(e["after"]["points"], cyan, f"added: {e['after']['label']}")
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()
