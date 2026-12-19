# Báo cáo token — CVAT Factory X (session Claude Code)

Đo lúc **2026-11-19T12:32:13+07:00**. Đọc thụ động transcript.jsonl (session chính) cộng `subagent_tokens` hệ thống báo; không chạy CLI lồng nhau.

## Session chính
- Số lượt gọi model: **95**
- Input mới: 238 | Output: **95,549** | Cache-creation: 456,035
- Cache-read: 16,266,607 (đọc lại context từ cache, không phải token mới)

## Subagents
Tổng **1,520,490** token / 19 lần chạy (không tách input/output).

| Việc | Token |
|---|---:|
| copy-factory-source | 80,610 |
| copy-env | 76,415 |
| copy-lab-reference | 70,233 |
| demo-dataset v1 (tu sinh, da bo) | 59,605 |
| demo-dataset v2 (du lieu lab that) | 64,840 |
| cli+dotenv | 93,446 |
| scale-module | 59,669 |
| docs+scripts | 58,600 |
| dashboard v1 | 75,967 |
| cvat-session | 75,439 |
| prelabel+routing | 68,656 |
| audit+write-guard+audit-codebase | 109,633 |
| dashboard agent-console | 70,111 |
| pull+live | 105,706 |
| fix-audit-blockers | 99,293 |
| review-experience | 68,744 |
| showcase-ui | 73,806 |
| demo-qa | 85,583 |
| showcase-orchestrator | 124,134 |

## Tổng
- Token "mới" ước tính (output + cache-creation + input chính + subagents): **2,072,312**
- Chưa gồm cache-read (16,266,607).

## Giới hạn
- Số đo dừng tại thời điểm trên; các lượt sau chưa tính.
- Subagent chỉ có tổng, không tách input/output.
- Chưa quy đổi ra chi phí tiền.
