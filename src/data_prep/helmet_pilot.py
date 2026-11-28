"""Read-only helpers for selecting a small HELMET Dataset annotation pilot."""

from __future__ import annotations

import argparse
import csv
import html
import io
import json
import re
import shutil
import urllib.request
import zipfile
from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO


LABEL_TOKEN = re.compile(r"(D|P[0-3])(Helmet|NoHelmet)")
YOLO_CLASSES = {
    0: "motorcycle",
    1: "pillion_helmet",
    2: "pillion_no_helmet",
    3: "rider_helmet",
    4: "rider_no_helmet",
}
IMAGE_MEMBER_PATTERN = re.compile(
    r"^part_[1-7]/(?P<clip_id>[^/]+)/(?P<frame_text>\d{2,3})\.jpg$",
    re.IGNORECASE,
)
SELECTION_FIELDS = (
    "source_archive",
    "annotation_member",
    "clip_id",
    "observation_site",
    "split",
    "track_id",
    "combined_label",
    "driver_helmet_status",
    "pillion_helmet_positions",
    "pillion_no_helmet_positions",
    "has_p0",
    "track_frame_start",
    "track_frame_end",
    "selected_frame_ids",
    "image_members",
    "source_motorcycle_bboxes",
    "selection_reason",
    "visual_review_status",
    "manual_annotation_status",
)
ANNOTATION_MANIFEST_FIELDS = (
    "record_id",
    "image_path",
    "source_archive",
    "source_member",
    "clip_id",
    "frame_id",
    "track_id",
    "combined_label",
    "source_motorcycle_bbox_x",
    "source_motorcycle_bbox_y",
    "source_motorcycle_bbox_width",
    "source_motorcycle_bbox_height",
    "object_role",
    "helmet_status",
    "class_id",
    "class_name",
    "xmin",
    "ymin",
    "xmax",
    "ymax",
    "image_width",
    "image_height",
    "annotator",
    "reviewer",
    "reviewer_decision",
    "notes",
)
ANNOTATION_TASK_FIELDS = (
    "image_name",
    "image_path",
    "source_archive",
    "source_member",
    "clip_id",
    "frame_id",
    "track_id",
    "combined_label",
    "source_motorcycle_bbox_x",
    "source_motorcycle_bbox_y",
    "source_motorcycle_bbox_width",
    "source_motorcycle_bbox_height",
    "driver_helmet_status_metadata",
    "pillion_helmet_positions_metadata",
    "visual_review_status",
    "annotation_status",
    "annotator",
    "reviewer",
    "notes",
)


@dataclass(frozen=True)
class RiderState:
    position: str
    helmet_status: str


def parse_combined_label(label: str) -> tuple[RiderState, ...]:
    """Parse labels such as DHelmetP0NoHelmetP1Helmet without guessing roles."""
    matches = list(LABEL_TOKEN.finditer(label))
    if not matches or "".join(match.group(0) for match in matches) != label:
        raise ValueError(f"Invalid HELMET combined label: {label!r}")
    states = tuple(RiderState(match.group(1), match.group(2)) for match in matches)
    positions = [state.position for state in states]
    if positions[0] != "D" or positions.count("D") != 1:
        raise ValueError(f"Label must contain exactly one leading driver: {label!r}")
    if len(set(positions)) != len(positions):
        raise ValueError(f"Duplicate rider position in label: {label!r}")
    expected_order = ["D", "P0", "P1", "P2", "P3"]
    if positions != sorted(positions, key=expected_order.index):
        raise ValueError(f"Rider positions are out of order: {label!r}")
    return states


def rear_pillion_helmet_positions(label: str) -> tuple[str, ...]:
    return tuple(
        state.position
        for state in parse_combined_label(label)
        if state.position in {"P1", "P2", "P3"} and state.helmet_status == "Helmet"
    )


def image_member_identity(member: str) -> tuple[str, int]:
    match = IMAGE_MEMBER_PATTERN.fullmatch(member)
    if not match:
        raise ValueError(f"Unexpected HELMET image member: {member!r}")
    frame_id = int(match.group("frame_text"))
    if not 1 <= frame_id <= 100:
        raise ValueError(f"Frame outside 1-100 in member: {member!r}")
    if match.group("frame_text") != f"{frame_id:02d}":
        raise ValueError(f"Non-canonical frame filename: {member!r}")
    return match.group("clip_id"), frame_id


def observation_site(clip_id: str) -> str:
    match = re.fullmatch(r"(.+)_\d+", clip_id)
    if not match:
        raise ValueError(f"Clip ID has no numeric suffix: {clip_id!r}")
    return match.group(1)


class HTTPRangeReader(io.RawIOBase):
    """Seekable HTTP file backed by byte-range requests.

    ``zipfile.ZipFile`` uses this to read the central directory and selected
    members without downloading the complete archive.
    """

    def __init__(
        self,
        url: str,
        *,
        size: int,
        fetcher: Callable[[int, int], bytes] | None = None,
    ) -> None:
        self.url = url
        self._size = size
        self._position = 0
        self.bytes_fetched = 0
        self.request_count = 0
        self._fetcher = fetcher or self._http_fetch

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            position = offset
        elif whence == io.SEEK_CUR:
            position = self._position + offset
        elif whence == io.SEEK_END:
            position = self._size + offset
        else:
            raise ValueError(f"Unsupported whence: {whence}")
        if position < 0:
            raise ValueError("Negative seek position")
        self._position = min(position, self._size)
        return self._position

    def read(self, size: int = -1) -> bytes:
        if self._position >= self._size:
            return b""
        if size is None or size < 0:
            end = self._size - 1
        else:
            end = min(self._position + size - 1, self._size - 1)
        if end < self._position:
            return b""
        start = self._position
        data = self._fetcher(start, end)
        expected = end - start + 1
        if len(data) != expected:
            raise IOError(f"Range {start}-{end} returned {len(data)} bytes, expected {expected}")
        self._position += len(data)
        self.bytes_fetched += len(data)
        self.request_count += 1
        return data

    def _http_fetch(self, start: int, end: int) -> bytes:
        request = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end}"})
        with urllib.request.urlopen(request, timeout=60) as response:
            if response.status != 206:
                raise IOError(f"Server ignored HTTP Range request: status={response.status}")
            content_range = response.headers.get("Content-Range", "")
            if not content_range.startswith(f"bytes {start}-{end}/"):
                raise IOError(f"Unexpected Content-Range: {content_range!r}")
            if content_range != f"bytes {start}-{end}/{self._size}":
                raise IOError(f"Remote archive size changed: {content_range!r}")
            return response.read(end - start + 2)


def list_remote_zip(url: str, size: int) -> tuple[list[dict[str, object]], dict[str, int]]:
    reader = HTTPRangeReader(url, size=size)
    with zipfile.ZipFile(reader) as archive:
        members = [
            {
                "filename": info.filename,
                "file_size": info.file_size,
                "compress_size": info.compress_size,
                "compress_type": info.compress_type,
                "crc": info.CRC,
                "is_dir": info.is_dir(),
            }
            for info in archive.infolist()
        ]
    transfer = {"requests": reader.request_count, "bytes_fetched": reader.bytes_fetched}
    return members, transfer


def read_remote_member(url: str, size: int, member: str) -> tuple[bytes, dict[str, int]]:
    reader = HTTPRangeReader(url, size=size)
    with zipfile.ZipFile(reader) as archive:
        payload = archive.read(member)
    transfer = {"requests": reader.request_count, "bytes_fetched": reader.bytes_fetched}
    return payload, transfer


def read_remote_members(
    url: str,
    size: int,
    members: Iterable[str],
    output_root: Path,
) -> dict[str, int]:
    requested = list(dict.fromkeys(members))
    reader = HTTPRangeReader(url, size=size)
    written = 0
    skipped = 0
    payload_bytes = 0
    with zipfile.ZipFile(reader) as archive:
        available = {info.filename: info for info in archive.infolist()}
        missing = [member for member in requested if member not in available]
        if missing:
            raise KeyError(f"Remote ZIP members are missing: {missing[:5]}")
        for member in requested:
            clip_id, frame_id = image_member_identity(member)
            output = output_root / clip_id / f"{frame_id:02d}.jpg"
            expected_size = available[member].file_size
            if output.is_file() and output.stat().st_size == expected_size:
                skipped += 1
                continue
            payload = archive.read(member)
            if len(payload) != expected_size:
                raise IOError(f"Extracted size mismatch for {member}")
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(payload)
            payload_bytes += len(payload)
            written += 1
    return {
        "requested_members": len(requested),
        "written_members": written,
        "skipped_existing_members": skipped,
        "payload_bytes": payload_bytes,
        "range_requests": reader.request_count,
        "range_bytes_fetched": reader.bytes_fetched,
    }


def load_inventory(path: Path) -> dict[tuple[str, int], str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    images: dict[tuple[str, int], str] = {}
    for member in payload["members"]:
        filename = member["filename"]
        if not filename.lower().endswith(".jpg"):
            continue
        identity = image_member_identity(filename)
        if identity in images:
            raise ValueError(f"Duplicate clip/frame image member: {identity}")
        images[identity] = filename
    return images


def load_splits(path: Path) -> dict[str, str]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    result = {row["video_id"]: row["Set"] for row in rows}
    if len(result) != len(rows):
        raise ValueError("Duplicate clip ID in data_split.csv")
    return result


def load_annotations(path: Path) -> dict[tuple[str, str], list[dict[str, str]]]:
    tracks: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    with zipfile.ZipFile(path) as archive:
        for member in archive.namelist():
            if not member.lower().endswith(".csv"):
                continue
            clip_id = Path(member).stem
            with archive.open(member) as stream:
                text = io.TextIOWrapper(stream, encoding="utf-8-sig")
                for row in csv.DictReader(text):
                    tracks[(clip_id, row["track_id"])].append(row)
    return dict(tracks)


def choose_representative_rows(
    rows: list[dict[str, str]], *, maximum: int = 3, minimum_gap: int = 10
) -> list[dict[str, str]]:
    candidates = sorted(
        rows,
        key=lambda row: (
            -(int(row["w"]) * int(row["h"])),
            int(row["frame_id"]),
        ),
    )
    chosen: list[dict[str, str]] = []
    for row in candidates:
        frame_id = int(row["frame_id"])
        if all(abs(frame_id - int(existing["frame_id"])) >= minimum_gap for existing in chosen):
            chosen.append(row)
        if len(chosen) == maximum:
            break
    return sorted(chosen, key=lambda row: int(row["frame_id"]))


def build_selection(
    inventory: dict[tuple[str, int], str],
    tracks: dict[tuple[str, str], list[dict[str, str]]],
    splits: dict[str, str],
) -> list[dict[str, str]]:
    clips = {clip_id for clip_id, _ in inventory}
    selection: list[dict[str, str]] = []
    for (clip_id, track_id), rows in sorted(tracks.items()):
        if clip_id not in clips:
            continue
        labels = {row["label"] for row in rows}
        if len(labels) != 1:
            raise ValueError(f"Track changes combined label: {(clip_id, track_id)}")
        label = next(iter(labels))
        states = parse_combined_label(label)
        helmet_positions = rear_pillion_helmet_positions(label)
        if not helmet_positions:
            continue
        selected = choose_representative_rows(rows)
        members: list[str] = []
        bbox_text: list[str] = []
        for row in selected:
            frame_id = int(row["frame_id"])
            identity = (clip_id, frame_id)
            if identity not in inventory:
                raise ValueError(f"Annotation frame has no image member: {identity}")
            members.append(inventory[identity])
            bbox_text.append(
                f"{frame_id}:{row['x']}:{row['y']}:{row['w']}:{row['h']}"
            )
        driver = next(state for state in states if state.position == "D")
        no_helmet_positions = tuple(
            state.position
            for state in states
            if state.position in {"P1", "P2", "P3"} and state.helmet_status == "NoHelmet"
        )
        selection.append(
            {
                "source_archive": "image/part_7.zip",
                "annotation_member": f"annotation/{clip_id}.csv",
                "clip_id": clip_id,
                "observation_site": observation_site(clip_id),
                "split": splits[clip_id],
                "track_id": track_id,
                "combined_label": label,
                "driver_helmet_status": driver.helmet_status,
                "pillion_helmet_positions": ";".join(helmet_positions),
                "pillion_no_helmet_positions": ";".join(no_helmet_positions),
                "has_p0": str(any(state.position == "P0" for state in states)).upper(),
                "track_frame_start": str(min(int(row["frame_id"]) for row in rows)),
                "track_frame_end": str(max(int(row["frame_id"]) for row in rows)),
                "selected_frame_ids": ";".join(row["frame_id"] for row in selected),
                "image_members": ";".join(members),
                "source_motorcycle_bboxes": ";".join(bbox_text),
                "selection_reason": "P1-P3 helmet label; frames maximize source motorcycle bbox area with >=10-frame separation",
                "visual_review_status": "PENDING",
                "manual_annotation_status": "NOT_STARTED",
            }
        )
    return selection


def write_csv(path: Path, rows: list[dict[str, str]], fields: Iterable[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields))
        writer.writeheader()
        writer.writerows(rows)


def validate_selection(rows: list[dict[str, str]]) -> None:
    identities = [(row["clip_id"], row["track_id"]) for row in rows]
    if len(identities) != len(set(identities)):
        raise ValueError("Duplicate motorcycle track in pilot selection")
    for row in rows:
        if not rear_pillion_helmet_positions(row["combined_label"]):
            raise ValueError(f"Selected track has no rear pillion helmet: {row['track_id']}")
        if row["has_p0"] not in {"TRUE", "FALSE"}:
            raise ValueError(f"Invalid P0 flag: {row['has_p0']}")


def write_annotation_manifest_template(path: Path) -> None:
    write_csv(path, [], ANNOTATION_MANIFEST_FIELDS)


def build_annotation_tasks(selection: list[dict[str, str]]) -> list[dict[str, str]]:
    tasks: list[dict[str, str]] = []
    for row in selection:
        frame_ids = row["selected_frame_ids"].split(";")
        members = row["image_members"].split(";")
        bboxes = row["source_motorcycle_bboxes"].split(";")
        if not (len(frame_ids) == len(members) == len(bboxes)):
            raise ValueError(f"Frame/member/bbox cardinality mismatch for {row['track_id']}")
        for frame_text, member, bbox_text in zip(frame_ids, members, bboxes, strict=True):
            bbox_frame, x, y, width, height = bbox_text.split(":")
            if bbox_frame != frame_text:
                raise ValueError(f"BBox frame mismatch for {row['track_id']}")
            image_name = f"{row['clip_id']}__f{int(frame_text):03d}.jpg"
            tasks.append(
                {
                    "image_name": image_name,
                    "image_path": f"reports/helmet_pilot_cvat_images/{image_name}",
                    "source_archive": row["source_archive"],
                    "source_member": member,
                    "clip_id": row["clip_id"],
                    "frame_id": frame_text,
                    "track_id": row["track_id"],
                    "combined_label": row["combined_label"],
                    "source_motorcycle_bbox_x": x,
                    "source_motorcycle_bbox_y": y,
                    "source_motorcycle_bbox_width": width,
                    "source_motorcycle_bbox_height": height,
                    "driver_helmet_status_metadata": row["driver_helmet_status"],
                    "pillion_helmet_positions_metadata": row["pillion_helmet_positions"],
                    "visual_review_status": "PENDING",
                    "annotation_status": "NOT_STARTED",
                    "annotator": "",
                    "reviewer": "",
                    "notes": "Metadata is candidate evidence only; inspect the image before drawing any box",
                }
            )
    return tasks


def package_cvat_images(
    tasks: list[dict[str, str]], source_root: Path, destination: Path
) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    for task in tasks:
        clip_id = task["clip_id"]
        frame_id = int(task["frame_id"])
        source = source_root / clip_id / f"{frame_id:02d}.jpg"
        if not source.is_file():
            raise FileNotFoundError(f"Selected source image is missing: {source}")
        target = destination / task["image_name"]
        if target.is_file() and target.stat().st_size == source.stat().st_size:
            continue
        shutil.copy2(source, target)


def write_review_html(
    path: Path,
    selection: list[dict[str, str]],
    tasks: list[dict[str, str]],
    *,
    image_base: str = "../helmet_pilot_cvat_images",
    selection_link: str = "../helmet_pilot_selection.csv",
    tasks_link: str = "../helmet_pilot_annotation_tasks.csv",
    review_link: str = "../helmet_pilot_annotation_manifest_template.csv",
    images_pending: bool = False,
) -> None:
    tasks_by_track: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for task in tasks:
        tasks_by_track[(task["clip_id"], task["track_id"])].append(task)
    sections: list[str] = []
    for row in selection:
        images: list[str] = []
        for task in tasks_by_track[(row["clip_id"], row["track_id"])]:
            image_name = html.escape(task["image_name"], quote=True)
            images.append(
                f'<a href="{html.escape(image_base, quote=True)}/{image_name}">'
                f'<img src="{html.escape(image_base, quote=True)}/{image_name}" loading="lazy" alt="{image_name}">'
                f'<span>Frame {html.escape(task["frame_id"])} · bbox xe '
                f'{html.escape(task["source_motorcycle_bbox_x"])},'
                f'{html.escape(task["source_motorcycle_bbox_y"])},'
                f'{html.escape(task["source_motorcycle_bbox_width"])},'
                f'{html.escape(task["source_motorcycle_bbox_height"])}</span></a>'
            )
        sections.append(
            '<section class="track">'
            f'<h2>{html.escape(row["clip_id"])} · {html.escape(row["track_id"])}</h2>'
            f'<p><b>Metadata label:</b> {html.escape(row["combined_label"])} · '
            f'<b>Pillion helmet:</b> {html.escape(row["pillion_helmet_positions"])} · '
            f'<b>Split gốc:</b> {html.escape(row["split"])}</p>'
            '<p class="pending">PENDING VISUAL REVIEW — metadata không thay thế xác minh ảnh.</p>'
            f'<div class="images">{"".join(images)}</div></section>'
        )
    document = f"""<!doctype html><html lang="vi"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>HELMET pilot review</title>
<style>body{{font:15px/1.5 system-ui,sans-serif;margin:0;background:#f4f6f8;color:#17212b}}main{{max-width:1500px;margin:auto;padding:24px}}.notice{{background:#fff3e8;border-left:5px solid #a44b18;padding:14px}}.track{{background:white;border:1px solid #d8e0e8;border-radius:10px;padding:16px;margin:18px 0}}.track h2{{overflow-wrap:anywhere}}.pending{{font-weight:700;color:#a33a1f}}.images{{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:12px}}.images a{{color:#52606d;text-decoration:none;display:flex;flex-direction:column}}.images img{{width:100%;height:auto;border-radius:6px;background:#111}}.images span{{padding-top:4px;font-size:13px}}</style>
</head><body><main><h1>HELMET — pilot annotation review</h1>
<p class="notice"><b>Chưa phải annotation.</b> {"Chưa tải ảnh; liên kết ảnh sẽ hoạt động sau khi chạy lệnh tải đã được duyệt." if images_pending else "Ảnh được lấy riêng bằng HTTP Range."} Label tổ hợp chỉ dùng chọn candidate; người gán nhãn phải xác minh vai trò và mũ trước khi vẽ bbox vùng đầu.</p>
<p>{len(selection)} motorcycle track theo metadata · {len(tasks)} frame · {len({row['observation_site'] for row in selection})} site: {html.escape(', '.join(sorted({row['observation_site'] for row in selection})))}. Không tính nhiều frame cùng track thành tình huống độc lập; metadata không chứng minh các clip khác nhau không ghi lại cùng xe.</p>
<p><a href="{html.escape(selection_link, quote=True)}">Selection CSV</a> · <a href="{html.escape(tasks_link, quote=True)}">Annotation tasks</a> · <a href="{html.escape(review_link, quote=True)}">Manual review CSV</a></p>
{"".join(sections)}</main></body></html>"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(document, encoding="utf-8")


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def validate_yolo_rows(rows: list[dict[str, str]]) -> None:
    for index, row in enumerate(rows, start=2):
        try:
            class_id = int(row["class_id"])
        except (KeyError, ValueError) as exc:
            raise ValueError(f"Invalid class_id at manifest row {index}") from exc
        if class_id not in YOLO_CLASSES:
            raise ValueError(f"Class ID outside 0-4 at manifest row {index}: {class_id}")
        if row.get("class_name") != YOLO_CLASSES[class_id]:
            raise ValueError(f"Class name mismatch at manifest row {index}")
        for field in ("x_center", "y_center", "width", "height"):
            value = float(row[field])
            if not 0.0 < value <= 1.0:
                raise ValueError(f"Invalid normalized {field} at manifest row {index}: {value}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--remote-url")
    parser.add_argument("--remote-size", type=int)
    parser.add_argument("--list-output", type=Path)
    parser.add_argument("--member")
    parser.add_argument("--member-output", type=Path)
    parser.add_argument("--prepare-selection", action="store_true")
    parser.add_argument("--inventory", type=Path, default=Path("reports/helmet_part7_inventory.json"))
    parser.add_argument("--annotation-zip", type=Path, default=Path("data/raw/helmet_candidate/annotation.zip"))
    parser.add_argument("--data-split", type=Path, default=Path("data/raw/helmet_candidate/data_split.csv"))
    parser.add_argument("--selection-output", type=Path, default=Path("reports/helmet_pilot_selection.csv"))
    parser.add_argument("--manifest-template", type=Path, default=Path("reports/helmet_pilot_annotation_manifest_template.csv"))
    parser.add_argument("--task-output", type=Path, default=Path("reports/helmet_pilot_annotation_tasks.csv"))
    parser.add_argument("--download-selected", action="store_true")
    parser.add_argument("--image-output", type=Path, default=Path("reports/helmet_pilot_images"))
    parser.add_argument("--cvat-image-dir", type=Path, default=Path("reports/helmet_pilot_cvat_images"))
    parser.add_argument("--package-cvat", action="store_true")
    parser.add_argument("--review-html", type=Path, default=Path("reports/helmet_pilot_review/index.html"))
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.prepare_selection:
        inventory = load_inventory(args.inventory)
        tracks = load_annotations(args.annotation_zip)
        splits = load_splits(args.data_split)
        selection = build_selection(inventory, tracks, splits)
        validate_selection(selection)
        write_csv(args.selection_output, selection, SELECTION_FIELDS)
        write_annotation_manifest_template(args.manifest_template)
        tasks = build_annotation_tasks(selection)
        write_csv(args.task_output, tasks, ANNOTATION_TASK_FIELDS)
        write_review_html(args.review_html, selection, tasks)
        result: dict[str, object] = {
            "selected_tracks": len(selection),
            "selected_frames": sum(len(row["image_members"].split(";")) for row in selection),
            "sites": sorted({row["observation_site"] for row in selection}),
        }
        if args.download_selected:
            if not args.remote_url or not args.remote_size:
                raise SystemExit("--remote-url and --remote-size are required with --download-selected")
            members = [member for row in selection for member in row["image_members"].split(";")]
            result["download"] = read_remote_members(
                args.remote_url, args.remote_size, members, args.image_output
            )
        if args.download_selected or args.package_cvat:
            package_cvat_images(tasks, args.image_output, args.cvat_image_dir)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    if not args.remote_url or not args.remote_size:
        raise SystemExit("--remote-url and --remote-size are required")
    if args.member:
        if not args.member_output:
            raise SystemExit("--member-output is required with --member")
        payload, transfer = read_remote_member(args.remote_url, args.remote_size, args.member)
        args.member_output.parent.mkdir(parents=True, exist_ok=True)
        args.member_output.write_bytes(payload)
        print(json.dumps({"member": args.member, "size": len(payload), **transfer}, indent=2))
        return 0
    members, transfer = list_remote_zip(args.remote_url, args.remote_size)
    payload = {"url": args.remote_url, "archive_size": args.remote_size, "transfer": transfer, "members": members}
    if args.list_output:
        write_json(args.list_output, payload)
    print(json.dumps({"member_count": len(members), **transfer}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
