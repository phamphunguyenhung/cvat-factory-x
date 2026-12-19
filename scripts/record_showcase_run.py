"""Ghi lai mot lan chay showcase THAT vao reports/recorded_run/ voi nhan RECORDED.

  python -X utf8 scripts/record_showcase_run.py record   # chup session hien co (event_log, anh, ket qua)
  python -X utf8 scripts/record_showcase_run.py replay   # in ban ghi (execution_mode=RECORDED)

Chi dong goi du lieu da co trong showcase_session.json; khong tao so lieu/timestamp moi ngoai
`recorded_at` (thoi diem ghi) va khong bao gio dat execution_mode=LIVE. Khong chua secret.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "artifacts" / "release_control_demo"
SESSION = DEMO / "showcase_session.json"
OUT = ROOT / "reports" / "recorded_run"
RECORD = OUT / "recorded_run.json"
_IMG = {".png", ".jpg", ".jpeg"}
_SECRET_KEY = re.compile(r"token|password|secret|authorization|cookie|api_?key", re.I)


def _scrub(obj):
    if isinstance(obj, dict):
        return {k: ("[REDACTED]" if _SECRET_KEY.search(str(k)) else _scrub(v)) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_scrub(v) for v in obj]
    return obj


def _git_commit() -> str | None:
    try:
        r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=10)
        return r.stdout.strip() or None if r.returncode == 0 else None
    except Exception:  # noqa: BLE001
        return None


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _collect_images(session: dict) -> list[Path]:
    """Chi lay anh nam trong artifacts/release_control_demo (anh that do session tham chieu)."""
    found: list[Path] = []
    for v in (session.get("artifacts") or {}).values():
        vals = v if isinstance(v, list) else [v]
        for x in vals:
            if isinstance(x, str):
                p = Path(x)
                p = p if p.is_absolute() else ROOT / p
                try:
                    p = p.resolve()
                    p.relative_to(DEMO.resolve())
                except (ValueError, OSError):
                    continue
                if p.is_file() and p.suffix.lower() in _IMG:
                    found.append(p)
    return found


def record(session_path: Path = SESSION, out_dir: Path = OUT) -> dict:
    if not session_path.is_file():
        raise SystemExit(f"Chua co {session_path}: chay showcase that truoc khi ghi.")
    s = json.loads(session_path.read_text(encoding="utf-8"))
    if s.get("execution_mode") != "LIVE":
        raise SystemExit(f"Chi ghi lai lan chay LIVE that (hien la {s.get('execution_mode')!r}).")
    if not s.get("event_log"):
        raise SystemExit("event_log trong: khong co gi that de ghi.")
    out_dir.mkdir(parents=True, exist_ok=True)
    images = []
    for p in _collect_images(s):
        dest = out_dir / "images" / p.name
        dest.parent.mkdir(exist_ok=True)
        shutil.copy2(p, dest)
        images.append({"name": p.name, "sha256": _sha(dest)})
    rec = {
        "label": "RECORDED",
        "execution_mode": "RECORDED",
        "recorded_from_mode": "LIVE",
        "session_id": s.get("session_id"),
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit(),
        "session": _scrub({k: v for k, v in s.items() if k != "execution_mode"}),
        "event_log": _scrub(s["event_log"]),
        "images": images,
    }
    (out_dir / "recorded_run.json").write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
    return rec


def load_recorded(path: Path = RECORD) -> dict | None:
    """Dung cho replay mode trong API: luon tra execution_mode=RECORDED, khong bao gio LIVE."""
    if not path.is_file():
        return None
    rec = json.loads(path.read_text(encoding="utf-8"))
    rec["execution_mode"] = "RECORDED"
    rec["label"] = "RECORDED"
    if isinstance(rec.get("session"), dict):
        rec["session"]["execution_mode"] = "RECORDED"
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["record", "replay"])
    a = ap.parse_args(argv)
    if a.cmd == "record":
        r = record()
        print(json.dumps({"label": r["label"], "session_id": r["session_id"], "events": len(r["event_log"]),
                          "images": len(r["images"]), "git_commit": r["git_commit"], "path": str(RECORD)}, indent=2))
        return 0
    r = load_recorded()
    if r is None:
        print("Chua co ban ghi RECORDED.", file=sys.stderr)
        return 1
    print(json.dumps(r, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
