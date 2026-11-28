"""Compile traceable, non-final RideSafe semantic-review suggestions.

This helper never edits the source review CSV.  It merges Codex suggestions into
a new CSV while preserving any row that differs from the original template,
then builds a local HTML evidence report.  Suggestions are always marked
NEEDS_REVIEW; only pre-existing human decisions may remain CONFIRMED.
"""

from __future__ import annotations

import argparse
import csv
import html
from collections import Counter
from pathlib import Path


KEY_FIELDS = ("video_id", "track_group", "rider_track_id")
EDITABLE_FIELDS = ("role", "helmet_status", "visual_quality", "reviewer_decision", "notes")
SUGGESTION_FIELDS = (
    "video_id",
    "track_group",
    "rider_track_id",
    "suggested_role",
    "suggested_helmet_status",
    "visual_quality",
    "evidence_frames",
    "evidence_image_paths",
    "confidence_level",
    "reason",
    "requires_human_confirmation",
)
ROLE_VALUES = {"DRIVER", "PILLION", "UNKNOWN"}
HELMET_VALUES = {"HELMET", "NO_HELMET", "UNKNOWN"}
QUALITY_VALUES = {"CLEAR", "PARTIAL", "INSUFFICIENT_VISUAL_EVIDENCE"}
DECISION_VALUES = {"PENDING", "NEEDS_REVIEW", "CONFIRMED", "REJECTED"}
CONFIDENCE_VALUES = {"HIGH", "MEDIUM", "LOW"}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def row_key(row: dict[str, str]) -> tuple[str, str, str]:
    return tuple(row[field] for field in KEY_FIELDS)  # type: ignore[return-value]


def _index_unique(rows: list[dict[str, str]], label: str) -> dict[tuple[str, str, str], dict[str, str]]:
    indexed: dict[tuple[str, str, str], dict[str, str]] = {}
    for row in rows:
        key = row_key(row)
        if key in indexed:
            raise ValueError(f"Duplicate {label} key: {key}")
        indexed[key] = row
    return indexed


def validate_suggestions(rows: list[dict[str, str]], report_root: Path) -> None:
    indexed = _index_unique(rows, "suggestion")
    if not indexed:
        raise ValueError("Suggestion CSV is empty")
    for key, row in indexed.items():
        missing = [field for field in SUGGESTION_FIELDS if field not in row]
        if missing:
            raise ValueError(f"Missing suggestion columns {missing} for {key}")
        if row["suggested_role"] not in ROLE_VALUES:
            raise ValueError(f"Invalid role for {key}: {row['suggested_role']}")
        if row["suggested_helmet_status"] not in HELMET_VALUES:
            raise ValueError(f"Invalid helmet status for {key}: {row['suggested_helmet_status']}")
        if row["visual_quality"] not in QUALITY_VALUES:
            raise ValueError(f"Invalid visual quality for {key}: {row['visual_quality']}")
        if row["confidence_level"] not in CONFIDENCE_VALUES:
            raise ValueError(f"Invalid confidence for {key}: {row['confidence_level']}")
        if row["requires_human_confirmation"].strip().lower() != "true":
            raise ValueError(f"Human confirmation must be required for {key}")
        for relative in row["evidence_image_paths"].split(";"):
            if not (report_root / relative).is_file():
                raise FileNotFoundError(f"Missing evidence image for {key}: {relative}")


def merge_reviews(
    baseline_rows: list[dict[str, str]],
    filled_rows: list[dict[str, str]],
    suggestion_rows: list[dict[str, str]],
) -> tuple[list[dict[str, str]], set[tuple[str, str, str]]]:
    baseline = _index_unique(baseline_rows, "baseline")
    filled = _index_unique(filled_rows, "filled")
    suggestions = _index_unique(suggestion_rows, "suggestion")
    if list(baseline) != list(filled) or list(baseline) != list(suggestions):
        raise ValueError("Baseline, filled, and suggestion row identities/order do not match")

    merged: list[dict[str, str]] = []
    preserved_manual: set[tuple[str, str, str]] = set()
    for key in baseline:
        original = baseline[key]
        current = filled[key]
        suggestion = suggestions[key]
        manually_changed = any(current.get(field, "") != original.get(field, "") for field in EDITABLE_FIELDS)
        if manually_changed:
            preserved_manual.add(key)
            merged.append(dict(current))
            continue
        merged.append(
            {
                "video_id": current["video_id"],
                "track_group": current["track_group"],
                "rider_track_id": current["rider_track_id"],
                "role": suggestion["suggested_role"],
                "helmet_status": suggestion["suggested_helmet_status"],
                "visual_quality": suggestion["visual_quality"],
                "reviewer_decision": "NEEDS_REVIEW",
                "notes": "CODEX_SUGGESTION_NOT_CONFIRMED: " + suggestion["reason"],
            }
        )
    return merged, preserved_manual


def validate_merged(
    baseline_rows: list[dict[str, str]],
    filled_rows: list[dict[str, str]],
    merged_rows: list[dict[str, str]],
    preserved_manual: set[tuple[str, str, str]],
) -> None:
    if len(merged_rows) != 25:
        raise ValueError(f"Expected exactly 25 rider rows, got {len(merged_rows)}")
    baseline_keys = [row_key(row) for row in baseline_rows]
    if baseline_keys != [row_key(row) for row in merged_rows]:
        raise ValueError("Output changed rider identities or row order")
    if len(set(baseline_keys)) != len(baseline_keys):
        raise ValueError("Unexpected duplicate rider row")
    filled = _index_unique(filled_rows, "filled")
    for row in merged_rows:
        key = row_key(row)
        if key in preserved_manual:
            if any(row.get(field, "") != filled[key].get(field, "") for field in EDITABLE_FIELDS):
                raise ValueError(f"Manual decision was not preserved for {key}")
            continue
        if row["role"] not in ROLE_VALUES:
            raise ValueError(f"Invalid output role for {key}")
        if row["helmet_status"] not in HELMET_VALUES:
            raise ValueError(f"Invalid output helmet status for {key}")
        if row["visual_quality"] not in QUALITY_VALUES:
            raise ValueError(f"Invalid output quality for {key}")
        if row["reviewer_decision"] != "NEEDS_REVIEW":
            raise ValueError(f"Codex-created row is not NEEDS_REVIEW for {key}")
    for row in merged_rows:
        if row["reviewer_decision"] not in DECISION_VALUES:
            raise ValueError(f"Invalid reviewer decision for {row_key(row)}")


def write_review_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[*KEY_FIELDS, "role", "helmet_status", "visual_quality", "reviewer_decision", "notes"],
        )
        writer.writeheader()
        writer.writerows(rows)


def _priority(row: dict[str, str]) -> tuple[int, str, int]:
    if row["suggested_role"] == "PILLION" and row["suggested_helmet_status"] == "HELMET":
        rank = 0
    elif row["confidence_level"] == "HIGH":
        rank = 1
    elif row["visual_quality"] == "PARTIAL":
        rank = 2
    else:
        rank = 3
    return rank, row["track_group"], int(row["rider_track_id"])


def build_html(
    path: Path,
    suggestions: list[dict[str, str]],
    preserved_manual: set[tuple[str, str, str]],
) -> None:
    role_counts = Counter(row["suggested_role"] for row in suggestions)
    helmet_counts = Counter(row["suggested_helmet_status"] for row in suggestions)
    unique_tracks = {(row["video_id"], row["rider_track_id"]) for row in suggestions}
    groups = {(row["video_id"], row["track_group"]) for row in suggestions}
    cards: list[str] = []
    for row in sorted(suggestions, key=_priority):
        links: list[str] = []
        for relative in row["evidence_image_paths"].split(";"):
            safe = html.escape(relative, quote=True)
            caption = html.escape(Path(relative).name)
            links.append(
                f'<a class="evidence" href="{safe}"><img src="{safe}" loading="lazy" alt="{caption}"><span>{caption}</span></a>'
            )
        key = row_key(row)
        preserved = " · giữ quyết định thủ công" if key in preserved_manual else ""
        cards.append(
            "<section class=\"card\">"
            f"<h2>{html.escape(row['track_group'])} · Rider {html.escape(row['rider_track_id'])}</h2>"
            "<div class=\"facts\">"
            f"<span>Role: <b>{html.escape(row['suggested_role'])}</b></span>"
            f"<span>Helmet: <b>{html.escape(row['suggested_helmet_status'])}</b></span>"
            f"<span>Ảnh: <b>{html.escape(row['visual_quality'])}</b></span>"
            f"<span>Confidence: <b>{html.escape(row['confidence_level'])}</b></span>"
            "</div>"
            f"<p><b>Frame:</b> {html.escape(row['evidence_frames'])}</p>"
            f"<p>{html.escape(row['reason'])}</p>"
            f"<p class=\"status\">NEEDS_REVIEW — gợi ý chưa được xác nhận{html.escape(preserved)}</p>"
            f"<div class=\"images\">{''.join(links)}</div>"
            "</section>"
        )
    document = f"""<!doctype html>
<html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>RideSafe Codex semantic review</title>
<style>
:root{{--bg:#f4f6f8;--card:#fff;--ink:#17212b;--muted:#52606d;--accent:#a33a1f;--line:#d9e0e7}}
*{{box-sizing:border-box}} body{{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,sans-serif}}
main{{max-width:1500px;margin:auto;padding:24px}} h1{{margin-bottom:4px}} .warning{{padding:14px;border-left:5px solid var(--accent);background:#fff3ef}}
.summary{{display:flex;flex-wrap:wrap;gap:10px;margin:18px 0}} .summary span,.facts span{{background:#edf2f7;padding:6px 10px;border-radius:6px}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:10px;margin:18px 0;padding:18px;box-shadow:0 2px 8px #0000000d}}
.card h2{{font-size:18px;overflow-wrap:anywhere}} .facts{{display:flex;flex-wrap:wrap;gap:8px}} .status{{color:var(--accent);font-weight:700}}
.images{{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:12px;align-items:start}}
.evidence{{display:flex;flex-direction:column;color:var(--muted);text-decoration:none;overflow-wrap:anywhere}}
.evidence img{{width:100%;max-height:430px;object-fit:contain;background:#111;border-radius:6px}} .evidence span{{font-size:12px;padding-top:4px}}
</style></head><body><main>
<h1>RideSafe pilot — Codex semantic review</h1>
<p class="warning"><b>Không phải nhãn đã xác nhận.</b> Toàn bộ kết quả Codex vẫn cần người dùng duyệt; báo cáo này không mở khóa normalization hoặc training.</p>
<div class="summary"><span>25 hàng rider</span><span>{len(unique_tracks)} rider track duy nhất</span><span>{len(groups)} track group độc lập</span><span>DRIVER {role_counts['DRIVER']}</span><span>PILLION {role_counts['PILLION']}</span><span>ROLE UNKNOWN {role_counts['UNKNOWN']}</span><span>HELMET {helmet_counts['HELMET']}</span><span>NO_HELMET {helmet_counts['NO_HELMET']}</span><span>HELMET UNKNOWN {helmet_counts['UNKNOWN']}</span></div>
<p>Thứ tự ưu tiên: PILLION+HELMET (nếu có), bằng chứng rõ, trường hợp partial/mâu thuẫn, rồi ảnh không đủ chất lượng. Ảnh sạch dùng để đánh giá ngữ nghĩa; ảnh có bbox chỉ dùng đối chiếu track.</p>
{''.join(cards)}
</main></body></html>"""
    path.write_text(document, encoding="utf-8")


def compile_review(report_root: Path) -> tuple[Path, Path]:
    baseline_path = report_root / "manual_group_review.csv"
    filled_path = report_root / "manual_group_review_filled.csv"
    suggestions_path = report_root / "review_suggestions.csv"
    output_csv = report_root / "manual_group_review_codex_suggested.csv"
    output_html = report_root / "codex_review_report.html"
    baseline_rows = read_csv(baseline_path)
    filled_rows = read_csv(filled_path)
    suggestion_rows = read_csv(suggestions_path)
    validate_suggestions(suggestion_rows, report_root)
    merged, preserved_manual = merge_reviews(baseline_rows, filled_rows, suggestion_rows)
    validate_merged(baseline_rows, filled_rows, merged, preserved_manual)
    write_review_csv(output_csv, merged)
    build_html(output_html, suggestion_rows, preserved_manual)
    return output_csv, output_html


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--report-root",
        type=Path,
        default=Path("reports/ridesafe_pilot_review_detailed"),
    )
    args = parser.parse_args()
    output_csv, output_html = compile_review(args.report_root)
    print(f"CSV: {output_csv}")
    print(f"HTML: {output_html}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
