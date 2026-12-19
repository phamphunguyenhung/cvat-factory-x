"""Bao cao token: doc THU DONG transcript.jsonl cua session Claude Code + cong subagent_tokens do he thong bao.

Dung:  python -X utf8 scripts/token_usage_report.py <transcript.jsonl> [subagents.json]
subagents.json: [{"task": "...", "tokens": 123}, ...]  (mac dinh: scripts/token_subagents.json neu co)
Ghi: reports/TOKEN_USAGE.json, docs/TOKEN_USAGE.md. Khong chay CLI long nhau.
"""
from __future__ import annotations

import collections
import datetime
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_main(transcript: Path) -> tuple[collections.Counter, int, str | None, str | None]:
    tot: collections.Counter = collections.Counter()
    seen: set = set()
    first = last = None
    for line in transcript.read_text(encoding="utf-8").splitlines():
        try:
            o = json.loads(line)
        except ValueError:
            continue
        m = o.get("message") or {}
        u = m.get("usage")
        if o.get("type") != "assistant" or not u:
            continue
        key = m.get("id") or o.get("uuid")
        if key in seen:
            continue
        seen.add(key)
        first = first or o.get("timestamp")
        last = o.get("timestamp")
        for k in ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"):
            tot[k] += u.get(k, 0) or 0
    return tot, len(seen), first, last


def main() -> int:
    transcript = Path(sys.argv[1])
    sub_path = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "scripts" / "token_subagents.json"
    subs = json.loads(sub_path.read_text(encoding="utf-8")) if sub_path.is_file() else []
    t, calls, first, last = read_main(transcript)
    sub_total = sum(s["tokens"] for s in subs)
    fresh = t["output_tokens"] + t["cache_creation_input_tokens"] + t["input_tokens"] + sub_total
    now = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    rep = {
        "measured_at": now,
        "method": "passive read of transcript.jsonl (main) + harness-reported subagent_tokens; no nested CLI",
        "main_session": {"assistant_calls": calls, "first_ts": first, "last_ts": last, **dict(t),
                         "note": "cache_read_input_tokens = context re-read from cache, not new tokens"},
        "subagents": {"runs": len(subs), "total_tokens": sub_total, "detail": subs,
                      "note": "total per run as reported; no input/output split"},
        "estimated_fresh_tokens": fresh,
    }
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "TOKEN_USAGE.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    md = [
        "# Báo cáo token — CVAT Factory X (session Claude Code)", "",
        f"Đo lúc **{now}**. Đọc thụ động transcript.jsonl (session chính) cộng `subagent_tokens` hệ thống báo; không chạy CLI lồng nhau.", "",
        "## Session chính", f"- Số lượt gọi model: **{calls}**",
        f"- Input mới: {t['input_tokens']:,} | Output: **{t['output_tokens']:,}** | Cache-creation: {t['cache_creation_input_tokens']:,}",
        f"- Cache-read: {t['cache_read_input_tokens']:,} (đọc lại context từ cache, không phải token mới)", "",
        "## Subagents", f"Tổng **{sub_total:,}** token / {len(subs)} lần chạy (không tách input/output).", "",
        "| Việc | Token |", "|---|---:|",
        *[f"| {s['task']} | {s['tokens']:,} |" for s in subs], "",
        "## Tổng",
        f"- Token \"mới\" ước tính (output + cache-creation + input chính + subagents): **{fresh:,}**",
        f"- Chưa gồm cache-read ({t['cache_read_input_tokens']:,}).", "",
        "## Giới hạn", "- Số đo dừng tại thời điểm trên; các lượt sau chưa tính.",
        "- Subagent chỉ có tổng, không tách input/output.", "- Chưa quy đổi ra chi phí tiền.", "",
    ]
    (ROOT / "docs" / "TOKEN_USAGE.md").write_text("\n".join(md), encoding="utf-8")
    print(f"main calls={calls} {dict(t)}\nsubagents={sub_total:,} fresh~{fresh:,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
