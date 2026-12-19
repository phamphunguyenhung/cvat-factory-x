"""Evidence views for the showcase: only real validator / restore results.

The orchestrator stores the real results of `gate_test()` and `restore()` in
`session["artifacts"]["gate"]` / `["restore"]` (dict, or path to a JSON file under
artifacts/release_control_demo). Nothing here invents values: a missing field is
reported as unavailable.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

API = "/api/showcase"


def _get(session: Any, key: str, default: Any = None) -> Any:
    if isinstance(session, dict):
        return session.get(key, default)
    return getattr(session, key, default)


def _artifact(session: Any, *names: str) -> dict[str, Any] | None:
    arts = _get(session, "artifacts", None) or {}
    for name in names:
        val = arts.get(name)
        if isinstance(val, dict):
            return val
        if isinstance(val, str) and val.lower().endswith(".json") and Path(val).is_file():
            try:
                data = json.loads(Path(val).read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except (OSError, ValueError):
                pass
    return None


def _first(d: dict[str, Any], *keys: str) -> Any:
    for k in keys:
        if d.get(k) not in (None, ""):
            return d[k]
    return None


def gate_evidence(session: Any) -> dict[str, Any]:
    g = _artifact(session, "gate", "gate_test")
    if not g:
        return {"available": False, "reason": "Chưa chạy TEST QUALITY GATE — chưa có kết quả validator thật."}
    has_orig = bool(_first(g, "original_path", "original_image"))
    has_corr = bool(_first(g, "corrupted_path", "corrupted_image"))
    return {
        "available": True,
        "original_png_url": f"{API}/evidence/image/original" if has_orig else None,
        "corrupted_png_url": f"{API}/evidence/image/corrupted" if has_corr else None,
        "rule": _first(g, "rule", "rule_id", "fault_type"),
        "frame": _first(g, "frame", "frame_index", "image_id"),
        "expected": _first(g, "expected"),
        "observed": _first(g, "observed"),
        "evidence_source": _first(g, "evidence_source", "source"),
        "decision": _first(g, "decision", "status"),
        "reason": _first(g, "reason", "message"),
        "rows": g.get("rows") if isinstance(g.get("rows"), list) else None,
    }


def restore_evidence(session: Any) -> dict[str, Any]:
    r = _artifact(session, "restore")
    if not r:
        return {"available": False, "reason": "Chưa chạy RESTORE — chưa có kết quả khôi phục thật."}
    orig = _first(r, "original_digest", "source_digest")
    rest = _first(r, "restored_digest", "digest")
    match = r.get("match")
    if match is None and orig and rest:
        match = orig == rest
    return {
        "available": True,
        "before": r.get("before"),
        "after": r.get("after"),
        "original_digest": orig,
        "restored_digest": rest,
        "match": match,
    }


def render_evidence_image(session: Any, kind: str) -> bytes | None:
    """PNG bytes of the real original/corrupted image with a caption band (Pillow)."""
    if kind not in ("original", "corrupted"):
        return None
    g = _artifact(session, "gate", "gate_test")
    if not g:
        return None
    path = _first(g, f"{kind}_path", f"{kind}_image")
    if not path or not Path(str(path)).is_file():
        return None
    from PIL import Image, ImageDraw

    img = Image.open(path).convert("RGB")
    label_file = _first(g, f"{kind}_label")
    if label_file and Path(str(label_file)).is_file():  # ve box tu file nhan THAT (YOLO) de thay khac biet
        draw = ImageDraw.Draw(img)
        classes = g.get("classes") or []
        for line in Path(str(label_file)).read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            try:
                ci, cx, cy, bw, bh = int(float(parts[0])), *[float(v) for v in parts[1:5]]
            except ValueError:
                continue
            x0, y0 = (cx - bw / 2) * img.width, (cy - bh / 2) * img.height
            x1, y1 = (cx + bw / 2) * img.width, (cy + bh / 2) * img.height
            color = (255, 140, 0) if kind == "corrupted" else (0, 220, 255)
            draw.rectangle([x0, y0, x1, y1], outline=color, width=3)
            name = classes[ci] if 0 <= ci < len(classes) else f"class {ci}"
            draw.text((x0 + 3, max(0, y0 - 12)), str(name), fill=color)
    img.thumbnail((960, 960))
    band = 28
    out = Image.new("RGB", (img.width, img.height + band), (11, 20, 38))
    out.paste(img, (0, band))
    cap = "ORIGINAL" if kind == "original" else "CORRUPTED (local copy)"
    ImageDraw.Draw(out).text((8, 8), f"{cap} | frame {_first(g, 'frame', 'frame_index', 'image_id')}", fill=(0, 220, 255))
    buf = io.BytesIO()
    out.save(buf, "PNG")
    return buf.getvalue()
