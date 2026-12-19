# Showcase V3 — Ma trận sở hữu file & hợp đồng liên module

Integration owner: **main agent** (duy nhất được sửa `dashboard\app.py` để `include_router` và ghép cuối).
Agent audit/trust (`a82f…`) đang sửa: `release_control\lineage\*`, `adapters\cvat_adapter.py`, `validators\privacy.py`, `release\gate.py`, `cli.py`, `agent\prelabel.py`, `agent\routing.py`, `dashboard\app.py` (endpoint approve). **Không ai khác sửa các file này.**

| Agent | Vùng GHI (độc quyền) |
|---|---|
| 1 CVAT Experience | `release_control\showcase\{session,orchestrator,events}.py`, `tests\test_showcase_session.py` |
| 2 Review Experience | `release_control\showcase\review.py`, `tests\test_showcase_review.py` |
| 3 Trust & Safety (= agent audit đang chạy) | các file audit nêu trên + `release_control\audit\*`, `tests\test_showcase_security.py` |
| 4 Showcase UI | `dashboard\static\showcase.{html,css,js}`, `release_control\showcase\{presenter_api,evidence_view}.py` |
| 5 Demo QA | `scripts\{preflight,start,reset}_showcase.ps1`, `scripts\record_showcase_run.py`, `tests\test_showcase_e2e.py`, `docs\SHOWCASE_SCRIPT.md` |

`release_control\showcase\__init__.py`: Agent 1 tạo (rỗng). Không agent nào xóa/ghi đè file của agent khác.

## Hợp đồng (code đúng tên)
**ShowcaseSession** (Agent 1, JSON ở `artifacts\release_control_demo\showcase_session.json`): `session_id, local_cvat_task_id, local_cvat_job_id, dataset_source, image_count, model_version, snapshot_digest, last_completed_stage, event_log[{ts,stage,event,detail}], artifacts{}, execution_mode ("LIVE"|"RECORDED"|"SIMULATED")`. Stage idempotent, có file lock, resume được, timestamp lấy từ sự kiện chạy thật.

**ShowcaseOrchestrator** (Agent 1): `start_mission(n=12)`, `annotate()`, `priorities(k=3)`, `sync_human()`, `gate_test()`, `trace()`, `restore()`, `state()`, `reset_presentation()` — mỗi hàm trả dict JSON-serializable; `reset_presentation` KHÔNG xóa task CVAT; `cleanup` là lệnh riêng đã có ở `cli_live cleanup`.

**review.py** (Agent 2): `get_priority_cards(session, k=3)->list[{frame,risk,reasons,confidence,review_status,thumb_url,cvat_frame_url}]`, `sync_human_corrections(session)->{changed:[{frame,before,after,provenance:"AI_CREATED->HUMAN_EDITED"}], unchanged_count}` (provenance lưu ở `artifacts\release_control_demo\provenance.json`; không sửa `prelabel.py`), `render_frame(session, frame, mode)->bytes` PNG với mode `raw|ai|reviewed|diff` (Pillow, toạ độ thật).

**evidence_view.py** (Agent 4): `gate_evidence(session)->{original_png_url, corrupted_png_url, rule, frame, expected, observed, evidence_source, decision, reason}` và `restore_evidence(session)->{before, after, original_digest, restored_digest, match}` — chỉ dùng kết quả validator/restore thật.

**presenter_api.py** (Agent 4): `router = APIRouter(prefix="/api/showcase")` với `GET /state`, `POST /mission/start`, `POST /ai/annotate`, `GET /review/cards`, `POST /review/sync`, `POST /gate/test`, `POST /trace`, `POST /restore`, `POST /reset` (chỉ trạng thái trình chiếu), `GET /image/{frame}?mode=`, `GET /evidence`, `GET /notes/{moment}`. Route trang: `GET /showcase` trả `showcase.html` (main agent sẽ mount). Router KHÔNG có endpoint approve/publish/accept.

**Quy tắc chung:** không in/log/commit credential; LIVE/RECORDED/SIMULATED luôn gắn nhãn; không bịa số liệu hay timestamp; không ghi lên server khác localhost; lỗi tiêm chỉ trên bản sao local; không tự approve/ACK.
