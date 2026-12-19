"""CLI live: python -X utf8 -m release_control.cli_live <lenh>. Hien noi: ingest, cleanup."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

COMMANDS = ["ingest", "prelabel", "route", "pull", "validate", "inject", "trace", "restore", "live", "cleanup"]


def cmd_ingest(args) -> int:
    from release_control.demo_session.session import create_session, job_url
    s = create_session(args.n)
    print(json.dumps({"task_id": s["task_id"], "job_id": s["job_id"], "task_name": s["task_name"],
                      "n_images": len(s["image_files"]), "job_url": job_url(s)}, ensure_ascii=False, indent=2))
    return 0


def cmd_cleanup(args) -> int:
    from release_control.demo_session.session import cleanup_session
    cleanup_session()
    print("Da xoa task cua session.")
    return 0


# ---------------------------------------------------------------- live flow (pull/validate/inject/trace/restore)
def _config():
    from release_control.config import ControlTowerConfig, load_dotenv
    load_dotenv()
    cfg = ControlTowerConfig.auto_discover()
    cfg.ensure_dirs()
    return cfg


def _live_dir(cfg):
    d = cfg.artifacts_dir / "release_control_demo" / "live"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _audit(cfg, action: str, target: str, inputs=None, outputs=None, evidence=None) -> None:
    """Ghi audit neu release_control.audit ton tai; khong bao gio lam hong luong chinh."""
    try:
        from release_control.audit import AuditLog
    except ImportError:
        return
    try:
        AuditLog(cfg.artifacts_dir / "release_control_demo" / "audit.jsonl").append(
            "release_control", action, target, inputs=inputs, outputs=outputs, evidence=evidence)
    except Exception as exc:  # noqa: BLE001
        print(f"[canh bao] audit that bai: {exc}", file=sys.stderr)


def _state_path(cfg):
    return _live_dir(cfg) / "state.json"


def _load_state(cfg) -> dict:
    sp = _state_path(cfg)
    if not sp.is_file():
        raise RuntimeError("Chua co du lieu pull: chay `pull` truoc.")
    return json.loads(sp.read_text(encoding="utf-8"))


def _save_state(cfg, st: dict) -> None:
    _state_path(cfg).write_text(json.dumps(st, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def _contract(manifest_dir) -> dict:
    m = json.loads((Path(manifest_dir) / "manifest.json").read_text(encoding="utf-8"))
    return {"expected_guideline_version": m.get("guideline_version", "v1.0"), "num_classes": m.get("num_classes", 80)}


def _summary(rep) -> dict:
    from release_control.cli import _top_evidence
    return {"passed": rep.passed, "status": rep.recommended_status, "severity": rep.severity_counts,
            "evidence": _top_evidence(rep)}


def do_pull(session: dict, cfg=None, client=None, source_dir=None) -> dict:
    """pull job -> dataset -> snapshot v1 -> ValidationEngine. Tra dict, ghi state.json."""
    from release_control.agent.pull import pull_job_to_dataset
    from release_control.db import ControlTowerDB
    from release_control.validators.gate import ValidationEngine
    from release_control.versions import SnapshotManager
    cfg = cfg or _config()
    out = _live_dir(cfg) / "pulled"
    pull_job_to_dataset(session, out, client=client, source_dir=source_dir)
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    dsid = manifest["dataset_id"]
    snap = SnapshotManager(config=cfg).create_snapshot(out, dsid, "v1", db=ControlTowerDB(cfg.db_path))
    rep = ValidationEngine.validate_dataset_report(out, contract=_contract(out))
    n_boxes = sum(e.get("n_boxes", 0) for e in manifest["images"])
    state = {"dataset_dir": str(out), "dataset_id": dsid, "snapshot_id": snap.snapshot_id,
             "manifest_sha256": snap.manifest_sha256, "n_images": len(manifest["images"]), "n_boxes": n_boxes,
             "skipped_shapes": manifest["source"]["skipped_shapes"], "validation": _summary(rep),
             "scene_split_simulated": True}
    _save_state(cfg, state)
    _audit(cfg, "pull", f"job:{session.get('job_id')}", inputs={"task_id": session.get("task_id")},
           outputs={"dataset_dir": str(out), "snapshot_id": snap.snapshot_id, "n_boxes": n_boxes,
                    "status": state["validation"]["status"]})
    return state


def do_validate(cfg=None) -> dict:
    from release_control.validators.gate import ValidationEngine
    cfg = cfg or _config()
    st = _load_state(cfg)
    rep = ValidationEngine.validate_dataset_report(st["dataset_dir"], contract=_contract(st["dataset_dir"]))
    res = _summary(rep)
    _audit(cfg, "validate", st["dataset_id"], outputs={"status": res["status"], "passed": res["passed"]})
    return res


def do_inject(cfg=None, faults=("T6", "T5"), seed: int = 42) -> dict:
    """Chen loi len BAN SAO local; khong dung toi CVAT va khong dung toi dataset da pull."""
    from release_control.fault_lab import FaultInjector
    from release_control.validators.gate import ValidationEngine
    cfg = cfg or _config()
    st = _load_state(cfg)
    bad = _live_dir(cfg) / "corrupt"
    FaultInjector(seed=seed).inject(st["dataset_dir"], bad, list(faults), seed=seed)
    parse_ok = bool(json.loads((bad / "manifest.json").read_text(encoding="utf-8")))
    rep = ValidationEngine.validate_dataset_report(bad, contract=_contract(st["dataset_dir"]),
                                                  reference_dir=st["dataset_dir"])
    res = {"faults": list(faults), "parse_ok": parse_ok, "corrupt_dir": str(bad), **_summary(rep)}
    st["corrupt_dir"] = str(bad)
    _save_state(cfg, st)
    _audit(cfg, "inject", st["dataset_id"], inputs={"faults": list(faults), "local_copy_only": True},
           outputs={"status": res["status"]}, evidence=res["evidence"])
    return res


def do_trace(cfg=None) -> dict:
    from release_control.cli import _make_gate_objs
    cfg = cfg or _config()
    st = _load_state(cfg)
    _, _, lt, _, impact, _ = _make_gate_objs(cfg)
    lt.record_edge(source_type="snapshot", source_id=st["snapshot_id"], target_type="model",
                   target_id="model:demo_detector", relation="trained_into", evidence_status="unverified",
                   metadata={"simulated": True, "note": "canh gia lap de demo"})
    br = impact.get_blast_radius(st["manifest_sha256"], include_unverified=True)
    edges = br["graph"]["edges"]
    nsim = sum(e["evidence_status"] != "verified" for e in edges)
    res = {"snapshots": len(br["snapshots"]), "releases": len(br["releases"]), "edges": len(edges),
           "verified": len(edges) - nsim, "simulated": nsim}
    _audit(cfg, "trace", st["dataset_id"], outputs=res)
    return res


def do_restore(cfg=None) -> dict:
    from release_control.db import ControlTowerDB
    from release_control.validators.gate import ValidationEngine
    from release_control.versions import RestoreManager
    cfg = cfg or _config()
    st = _load_state(cfg)
    out = _live_dir(cfg) / "restored_v2"
    r = RestoreManager(config=cfg).restore_snapshot(st["snapshot_id"], out, db=ControlTowerDB(cfg.db_path))
    rep = ValidationEngine.validate_dataset_report(out, contract=_contract(out))
    res = {"digest_match": r["restored_digest"] == st["snapshot_id"], "restored_dir": str(out), **_summary(rep),
           "note": "Khong publish/ACK: can --approver/--consumer that qua `release_control.cli release`."}
    _audit(cfg, "restore", st["dataset_id"], outputs={"digest_match": res["digest_match"], "status": res["status"]})
    return res


def _emit(res: dict) -> None:
    print(json.dumps(res, indent=2, ensure_ascii=False, default=str))


def cmd_pull(args) -> int:
    from release_control.demo_session.session import load_session
    _emit(do_pull(load_session()))
    return 0


def cmd_validate(args) -> int:
    res = do_validate()
    _emit(res)
    return 0 if res["passed"] else 1


def cmd_inject(args) -> int:
    _emit(do_inject(faults=args.faults, seed=args.seed))
    return 0


def cmd_trace(args) -> int:
    _emit(do_trace())
    return 0


def cmd_restore(args) -> int:
    res = do_restore()
    _emit(res)
    return 0 if res["digest_match"] and res["passed"] else 1


def cmd_prelabel(args) -> int:
    from release_control.agent.prelabel import run_prelabel
    from release_control.demo_session.session import load_session
    _emit(run_prelabel(load_session()))
    return 0


def cmd_route(args) -> int:
    from release_control.agent.routing import route
    from release_control.demo_session.session import load_session
    _emit(route(load_session()))
    return 0


def run_live_tail(s: dict, cfg) -> int:
    """pull -> validate -> inject -> trace -> restore (sau buoc nguoi duyet)."""
    st = do_pull(s, cfg)
    print(f"[4/8] pull: {st['n_images']} anh, {st['n_boxes']} box -> snapshot {st['snapshot_id'][:12]}; "
          f"validate={st['validation']['status']}")
    v = do_validate(cfg)
    print(f"[5/8] validate: passed={v['passed']} status={v['status']}")
    inj = do_inject(cfg)
    print(f"[6/8] inject {inj['faults']} (ban sao local): parse_ok={inj['parse_ok']} status={inj['status']} "
          f"evidence={len(inj['evidence'])}")
    for e in inj["evidence"]:
        print(f"      {e['code']} {e['image_id']} {e['file_path']}")
    tr = do_trace(cfg)
    print(f"[7/8] trace: {tr['edges']} canh ({tr['verified']} verified, {tr['simulated']} simulated)")
    rs = do_restore(cfg)
    print(f"[8/8] restore: digest_match={rs['digest_match']} validate={rs['status']}. {rs['note']}")
    ok = v["passed"] and rs["digest_match"] and rs["passed"] and inj["status"] == "HOLD"
    print("KET QUA: " + ("DAT" if ok else "KHONG DAT (xem chi tiet o tren)"))
    return 0 if ok else 1


def cmd_live(args) -> int:
    """ingest -> prelabel -> route -> (cho nguoi duyet) -> pull -> validate -> inject -> trace -> restore."""
    from release_control.demo_session.session import create_session, job_url
    cfg = _config()
    s = create_session(args.n)
    _audit(cfg, "ingest", f"task:{s['task_id']}", outputs={"job_id": s["job_id"], "n_images": len(s["image_files"])})
    print(f"[1/8] ingest: task {s['task_id']} job {s['job_id']} -> {job_url(s)} (job trong, 0 shape)")
    try:
        from release_control.agent.prelabel import run_prelabel
        from release_control.agent.routing import route
    except ImportError as exc:
        print(f"LOI: thieu module phu thuoc ({exc}).", file=sys.stderr)
        return 1
    for i, (name, fn) in enumerate((("prelabel", run_prelabel), ("route", route)), start=2):
        res = fn(s)
        _audit(cfg, name, f"task:{s['task_id']}", outputs=res if isinstance(res, dict) else None)
        print(f"[{i}/8] {name}: " + json.dumps(res, ensure_ascii=False, default=str)[:300])
    if args.no_wait:
        print("[--no-wait] bo qua buoc cho nguoi: dataset pull la nhan nhap cua agent (CHUA duoc nguoi duyet).")
    else:
        print(f"CHỜ NGƯỜI DUYỆT trong CVAT: {job_url(s)}")
        input("Sua xong trong CVAT, bam Enter de pull... ")
    return run_live_tail(s, cfg)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="release_control.cli_live")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("ingest", help="Tao task/job CVAT local moi")
    p.add_argument("--n", type=int, default=20)
    p.set_defaults(func=cmd_ingest)
    sub.add_parser("cleanup", help="Xoa task cua session").set_defaults(func=cmd_cleanup)
    for c, fn in (("prelabel", cmd_prelabel), ("route", cmd_route), ("pull", cmd_pull), ("validate", cmd_validate),
                  ("trace", cmd_trace), ("restore", cmd_restore)):
        sub.add_parser(c).set_defaults(func=fn)
    p = sub.add_parser("inject", help="Chen loi len ban sao local cua dataset da pull")
    p.add_argument("--faults", nargs="+", default=["T6", "T5"])
    p.add_argument("--seed", type=int, default=42)
    p.set_defaults(func=cmd_inject)
    p = sub.add_parser("live", help="Chay tuan tu ingest->...->restore")
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--no-wait", action="store_true", help="Khong cho nguoi duyet (chay tu dong de kiem thu)")
    p.set_defaults(func=cmd_live)
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except Exception as e:  # noqa: BLE001
        print(f"LOI: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
