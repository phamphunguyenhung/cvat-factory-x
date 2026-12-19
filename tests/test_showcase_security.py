"""Showcase security: khong secret, write-guard, khong approve/publish/accept, reset khong xoa task."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from release_control.audit import WriteDenied, guard_write, redact

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "artifacts" / "release_control_demo"
SESSION = {"task_id": 42}
FORBIDDEN = re.compile(r"approve|publish|accept|ack", re.I)


def _env_secrets() -> list[str]:
    out: list[str] = []
    env = ROOT / ".env"
    if env.is_file():
        for line in env.read_text(encoding="utf-8", errors="ignore").splitlines():
            k, _, v = line.partition("=")
            v = v.strip().strip("\"'")
            if re.search(r"token|password|secret|key|pat", k, re.I) and len(v) >= 8:
                out.append(v)
    return out


def _scan_targets() -> list[Path]:
    files: list[Path] = []
    for pat in ("dashboard/static/showcase.*", "release_control/showcase/*.py", "scripts/*showcase*",
                "docs/SHOWCASE_*.md", "reports/recorded_run/**/*.json"):
        files += [p for p in ROOT.glob(pat) if p.is_file()]
    if DEMO.is_dir():
        files += [p for p in DEMO.rglob("*") if p.is_file() and p.suffix in {".json", ".jsonl", ".log", ".txt"}]
    return files


# ---------------------------------------------------------------- secrets
def test_no_secret_value_in_outputs():
    secrets = _env_secrets()
    if not secrets:
        pytest.skip("khong co secret trong .env de quet")
    for p in _scan_targets():
        text = p.read_text(encoding="utf-8", errors="ignore")
        for s in secrets:
            assert s not in text, f"secret lo trong {p.relative_to(ROOT)}"


def test_redact_strips_token_keys():
    red = redact({"CVAT_LOCAL_TOKEN": "abc12345678", "nested": {"password": "x" * 9, "ok": 1}})
    assert "abc12345678" not in json.dumps(red) and red["nested"]["ok"] == 1


def test_recorder_scrubs_secret_keys():
    import importlib.util
    spec = importlib.util.spec_from_file_location("rec", ROOT / "scripts" / "record_showcase_run.py")
    rec = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rec)
    out = rec._scrub({"a": {"api_key": "zzz", "Authorization": "Bearer q", "frame": 1}})
    assert out["a"]["api_key"] == "[REDACTED]" and out["a"]["Authorization"] == "[REDACTED]" and out["a"]["frame"] == 1


# ---------------------------------------------------------------- write-guard
@pytest.mark.parametrize("host", ["https://edufun.ai", "http://edufun.ai:8080", "10.0.0.5", "http://example.com"])
def test_guard_blocks_foreign_host(host, monkeypatch):
    monkeypatch.delenv("RC_READ_ONLY", raising=False)
    with pytest.raises(WriteDenied):
        guard_write(host, 42, SESSION)


def test_guard_blocks_foreign_task(monkeypatch):
    monkeypatch.delenv("RC_READ_ONLY", raising=False)
    for t in (7, None, "43"):
        with pytest.raises(WriteDenied):
            guard_write("http://localhost:8080", t, SESSION)


def test_guard_blocks_read_only(monkeypatch):
    monkeypatch.setenv("RC_READ_ONLY", "1")
    with pytest.raises(WriteDenied):
        guard_write("http://localhost:8080", 42, SESSION)


def test_guard_allows_local_own_task(monkeypatch):
    monkeypatch.setenv("RC_READ_ONLY", "0")
    guard_write("http://localhost:8080", 42, SESSION)
    guard_write("http://127.0.0.1:8080", "42", SESSION)


# ---------------------------------------------------------------- khong co approve/publish/accept
def test_no_approve_publish_accept_routes():
    pa = pytest.importorskip("release_control.showcase.presenter_api")
    paths = [getattr(r, "path", "") for r in pa.router.routes]
    assert paths, "router rong"
    bad = [p for p in paths if FORBIDDEN.search(p)]
    assert not bad, f"endpoint bi cam: {bad}"
    assert all(p.startswith("/api/showcase") for p in paths)


def test_ui_has_no_approve_buttons():
    for p in (ROOT / "dashboard" / "static").glob("showcase.*"):
        text = p.read_text(encoding="utf-8", errors="ignore")
        assert not re.search(r"/api/showcase/\S*(approve|publish|accept|ack)", text, re.I), p.name


# ---------------------------------------------------------------- reset khong xoa task
def test_reset_script_only_cleans_behind_flag():
    ps = (ROOT / "scripts" / "reset_showcase.ps1").read_text(encoding="utf-8")
    assert "[switch]$CleanupTasks" in ps
    assert ps.count("cli_live cleanup") == 1
    blk = ps[ps.index("if ($CleanupTasks)"):]
    assert "cli_live cleanup" in blk and "khong khop" in blk  # doi chieu task id truoc khi xoa
    assert "cli_live cleanup" not in ps[:ps.index("if ($CleanupTasks)")]
    assert "DELETE" not in ps and "Remove-Item -Recurse" not in ps


def test_orchestrator_reset_does_not_delete_task():
    pytest.importorskip("release_control.showcase.orchestrator")
    src = (ROOT / "release_control" / "showcase" / "orchestrator.py").read_text(encoding="utf-8")
    m = re.search(r"def reset_presentation\(.*?(?=\n    def |\Z)", src, re.S)
    assert m, "thieu reset_presentation"
    assert "cleanup" not in m.group(0) and "DELETE" not in m.group(0)
