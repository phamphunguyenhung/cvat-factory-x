# Kịch bản demo 5 phút

Dữ liệu: dataset thực của bài lab Day 10, `labs\K5-L23-Day10-Dataset-Release-Handover\data_source` (ví dụ `coco250`). Chạy: `scripts\run_demo.ps1` (hoặc `run_demo.sh`) rồi mở dashboard `python -X utf8 -m uvicorn dashboard.app:app --port 8765`. Con số cụ thể lấy từ output thật, không đọc từ kịch bản này.

| Phút | Bước | Làm gì | Nói gì / chỉ ra gì |
| :-- | :-- | :-- | :-- |
| 0:00–0:45 | 1. Load | Nạp subset dataset, tạo manifest và snapshot gốc | Dataset sạch có digest cố định; nguồn chỉ đọc |
| 0:45–1:45 | 2. Inject | Chèn lỗi T6 (class swap) và T5 (bbox drift) bằng fault_lab, có seed | Đây là lỗi ngữ nghĩa: file vẫn mở được, schema vẫn hợp lệ |
| 1:45–2:45 | 3. Validate / HOLD | Chạy validators trên bản lỗi | Release gate trả HOLD vì có lỗi mức critical; chỉ ra issue T5/T6 và frame bị ảnh hưởng |
| 2:45–3:30 | 4. Trace | Mở lineage/impact trên dashboard | Chỉ hiện cạnh có sự kiện đã ghi; run mô phỏng được gắn nhãn simulated |
| 3:30–4:15 | 5. Recover | Restore snapshot gốc, validate lại | Digest khớp snapshot gốc; trạng thái thoát HOLD nếu validate sạch (kiểm tra thực tế) |
| 4:15–5:00 | 6. Evidence | Mở release evidence/passport | Thiếu QC/privacy thì không release; không có ACK thì không ghi ACCEPTED |

Lưu ý khi trình bày: nếu một bước lỗi hoặc kết quả khác kỳ vọng thì nói đúng như vậy; không chỉnh số liệu. Mục tiêu 2 triệu frame chưa đạt (xem `ACCEPTANCE.md`).

## Demo live trên job CVAT mới (CVAT local)

Chi tiết luồng: `DEMO_EXPERIENCE.md`. Cần CVAT local chạy ở `http://localhost:8080` và credential local (`CVAT_LOCAL_TOKEN` hoặc `CVAT_LOCAL_USER` + `CVAT_LOCAL_PASSWORD`). Agent chỉ ghi vào task do chính nó tạo (write-guard); không chạm `cvat.edufun.ai`.

| Bước | Lệnh (`python -X utf8 -m release_control.cli_live ...`) | Chỉ ra gì |
| :-- | :-- | :-- |
| 0 | `ingest --n 20` | Task `RC-DEMO-<giờ>` mới, job trống (0 shape), link mở job |
| 1 | `prelabel` | Box nháp `source=auto` xuất hiện trong job |
| 2 | `route` | Hàng đợi review theo điểm rủi ro (không phải bằng chứng đúng/sai) |
| 3 | (trong CVAT) | Người duyệt sửa tay vài frame; agent không tự duyệt |
| 4 | `pull` | Export job -> YOLO + `manifest.json` (sha256 thật) -> snapshot v1 -> validate. `scene_id`/`split` lấy từ manifest nguồn và là giả lập |
| 5 | `inject` | T6+T5 chỉ trên bản sao local -> vẫn parse được -> HOLD + bằng chứng |
| 6 | `trace` | Cạnh lineage; cạnh giả lập gắn `simulated` |
| 7 | `restore` | Restore snapshot sạch, so digest, validate lại; không publish/ACK nếu không có `--approver`/`--consumer` thật |

Chạy gộp: `scripts\run_demo_live.ps1` (dừng ở "CHỜ NGƯỜI DUYỆT trong CVAT" rồi Enter). Chạy tự động để kiểm thử: `scripts\run_demo_live.ps1 -NoWait -N 10` (bước người bị bỏ qua, nhãn pull là nhãn nháp của agent, chưa ai duyệt). Dọn: `... cli_live cleanup` (chỉ xóa task trong `session.json`). Audit log: `artifacts\release_control_demo\audit.jsonl`.
