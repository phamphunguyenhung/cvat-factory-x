# Kịch bản trình chiếu 5 phút — CVAT Factory X

Chuẩn bị (trước giờ G): `scripts\preflight_showcase.ps1` phải in **READY**, rồi `scripts\start_showcase.ps1` và mở `http://localhost:8765/showcase`. Mở sẵn tab CVAT local ở job demo. Luôn nhìn nhãn chế độ trên màn hình: **LIVE** / **RECORDED** / **SIMULATED**. Không bao giờ nói "live" khi nhãn là RECORDED.

## Khoảnh khắc 1 — Nhiệm vụ (0:00–1:00)
Bấm **Start mission**. Cho khán giả thấy job CVAT trống vừa tạo trên máy local.
> "Đây là lô dữ liệu lái xe tự động. Job còn trống, chưa có nhãn nào. Mục tiêu: AI gán nháp, người duyệt, và hệ thống chặn dữ liệu lỗi trước khi phát hành."

## Khoảnh khắc 2 — AI gán nháp (1:00–2:00)
Bấm **AI annotate**. Chuyển sang tab CVAT, tải lại để thấy bbox mới (source=auto).
> "YOLO gán nháp thẳng vào CVAT. Mọi thứ AI tạo đều được đánh dấu AI_CREATED, chưa phải nhãn đã duyệt."

## Khoảnh khắc 3 — Con người duyệt (2:00–3:00)
Mở 3 thẻ ưu tiên (rủi ro cao nhất). Sửa 1 bbox trong CVAT, bấm **Sync human**.
> "Hệ thống chỉ đưa ra 3 khung đáng nghi nhất, kèm lý do. Tôi sửa một box, và bên này ghi nhận đúng khung đã đổi: AI_CREATED chuyển thành HUMAN_EDITED. Hệ thống không tự duyệt thay người."

## Khoảnh khắc 4 — Gate chặn lỗi (3:00–4:00)
Bấm **Gate test**. Chỉ vào ảnh gốc và ảnh bị tiêm lỗi cạnh nhau, rule vi phạm, expected so với observed.
> "Tôi cố ý tiêm lỗi, nhưng chỉ trên bản sao local, dữ liệu gốc và CVAT không bị đụng. Gate trả HOLD, nêu rõ rule, khung và lý do. Đây là bằng chứng từ validator thật, không phải ảnh minh hoạ."

## Khoảnh khắc 5 — Truy vết và khôi phục (4:00–5:00)
Bấm **Trace** rồi **Restore**. Chỉ vào hai digest.
> "Truy ngược từ lỗi về snapshot nguồn, rồi khôi phục. Digest trước và sau khớp nhau, tức là trả về đúng từng byte. Quyết định phát hành vẫn thuộc về con người; hệ thống không có nút tự approve."

## Sau buổi / sự cố
- Chạy lại từ đầu: `scripts\reset_showcase.ps1` (chỉ reset trạng thái trình chiếu, **không** xoá task CVAT). Xoá task của chính showcase: `-CleanupTasks`.
- CVAT sập giữa chừng: ghi sẵn một lần chạy thật bằng `python -X utf8 scripts\record_showcase_run.py record`, và trình chiếu bằng `replay`, màn hình sẽ hiện nhãn **RECORDED**; nói rõ với khán giả đây là bản ghi.
- Có người hỏi "có chạy thật không": mở `event_log` trong `/api/showcase/state`, timestamp lấy từ sự kiện thực.
