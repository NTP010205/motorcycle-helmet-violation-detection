from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


MEDIA_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".jpg", ".jpeg", ".png"}


class RideSafeAuditError(RuntimeError):
    pass


def _tag(value: str) -> str:
    return value.rsplit("}", 1)[-1]


def _as_int(value: str | None) -> int | None:
    if value is None:
        return None
    try:
        numeric = float(value.strip())
    except (TypeError, ValueError):
        return None
    if not math.isfinite(numeric) or not numeric.is_integer():
        return None
    return int(numeric)


def _as_float(value: str | None) -> float | None:
    try:
        numeric = float(value) if value is not None else None
    except (TypeError, ValueError):
        return None
    return numeric if numeric is not None and math.isfinite(numeric) else None


def _attribute_map(box: ET.Element) -> dict[str, str]:
    output: dict[str, str] = {}
    for child in box:
        if _tag(child.tag) == "attribute":
            name = str(child.attrib.get("name", "")).strip()
            if name:
                output[name] = (child.text or "").strip()
    return output


@dataclass
class VisibleBox:
    track_id: str
    label: str
    frame: int
    keyframe: int | None
    bbox: tuple[float, float, float, float]
    association_id: int | None = None
    motor_track_id: int | None = None

    def compact_bbox(self) -> str:
        return f"{self.track_id}:{self.bbox[0]:.3f},{self.bbox[1]:.3f},{self.bbox[2]:.3f},{self.bbox[3]:.3f}"


@dataclass
class TrackSummary:
    track_id: str
    label: str
    valid_frames: set[int] = field(default_factory=set)
    association_values: Counter[str] = field(default_factory=Counter)
    motor_values: Counter[str] = field(default_factory=Counter)

    def consistent_id(self, attribute: str) -> tuple[str, int | None]:
        values = self.association_values if attribute == "association_id" else self.motor_values
        if not values:
            return "MISSING", None
        if len(values) != 1:
            return "MIXED", None
        raw = next(iter(values))
        parsed = _as_int(raw)
        return (raw if parsed is not None else "INVALID"), parsed


@dataclass
class ParsedXml:
    file: str
    video_key: str
    metadata: dict[str, Any]
    tracks: dict[str, TrackSummary]
    frames: dict[int, dict[str, dict[str, VisibleBox]]]
    counters: Counter[str]
    label_tracks: Counter[str]
    label_box_total: Counter[str]
    label_visible: Counter[str]
    label_valid: Counter[str]
    label_invalid: Counter[str]
    label_unique_track_frame: Counter[str]
    label_keyframe: Counter[str]
    label_interpolated: Counter[str]
    label_keyframe_unknown: Counter[str]
    label_nonbox_shapes: dict[str, Counter[str]]
    association_box_values: Counter[str]
    motor_box_values: Counter[str]
    issues: list[dict[str, Any]]


def parse_ridesafe_xml(path: str | Path, *, max_issue_examples: int = 100) -> ParsedXml:
    xml_path = Path(path)
    metadata: dict[str, Any] = {
        "job_size_filtered_frames": None,
        "start_frame": None,
        "stop_frame": None,
        "frame_filter": None,
        "frame_step": None,
        "width": None,
        "height": None,
        "mode": None,
    }
    tracks: dict[str, TrackSummary] = {}
    frames: dict[int, dict[str, dict[str, VisibleBox]]] = defaultdict(lambda: defaultdict(dict))
    counters: Counter[str] = Counter()
    label_tracks: Counter[str] = Counter()
    label_box_total: Counter[str] = Counter()
    label_visible: Counter[str] = Counter()
    label_valid: Counter[str] = Counter()
    label_invalid: Counter[str] = Counter()
    label_unique_track_frame: Counter[str] = Counter()
    label_keyframe: Counter[str] = Counter()
    label_interpolated: Counter[str] = Counter()
    label_keyframe_unknown: Counter[str] = Counter()
    label_nonbox_shapes: dict[str, Counter[str]] = defaultdict(Counter)
    association_box_values: Counter[str] = Counter()
    motor_box_values: Counter[str] = Counter()
    issues: list[dict[str, Any]] = []
    current_track: TrackSummary | None = None
    stack: list[str] = []

    try:
        iterator = ET.iterparse(xml_path, events=("start", "end"))
        for event, elem in iterator:
            name = _tag(elem.tag)
            if event == "start":
                stack.append(name)
                if name == "track":
                    track_id = str(elem.attrib.get("id", "MISSING"))
                    label = str(elem.attrib.get("label", "MISSING"))
                    current_track = TrackSummary(track_id=track_id, label=label)
                    if track_id in tracks:
                        counters["duplicate_track_id_count"] += 1
                    tracks[track_id] = current_track
                    label_tracks[label] += 1
                continue

            path_tail = tuple(stack[-4:])
            if current_track is None:
                text = (elem.text or "").strip()
                if path_tail[-2:] == ("job", "size"):
                    metadata["job_size_filtered_frames"] = _as_int(text)
                elif name == "start_frame" and "job" in stack:
                    metadata["start_frame"] = _as_int(text)
                elif name == "stop_frame" and "job" in stack:
                    metadata["stop_frame"] = _as_int(text)
                elif name == "frame_filter" and "job" in stack:
                    metadata["frame_filter"] = text
                    match = re.search(r"(?:^|,)\s*step\s*=\s*(\d+)", text)
                    metadata["frame_step"] = int(match.group(1)) if match else None
                elif name == "mode" and "job" in stack:
                    metadata["mode"] = text
                elif name == "width" and "original_size" in stack:
                    metadata["width"] = _as_int(text)
                elif name == "height" and "original_size" in stack:
                    metadata["height"] = _as_int(text)

            if name == "box":
                counters["box_elements_total"] += 1
                if current_track is None:
                    counters["untracked_box_elements"] += 1
                else:
                    label = current_track.label
                    label_box_total[label] += 1
                    if elem.attrib.get("outside") != "0":
                        counters["box_elements_outside_not_zero"] += 1
                    else:
                        label_visible[label] += 1
                        counters["visible_box_elements_outside0"] += 1
                        frame = _as_int(elem.attrib.get("frame"))
                        keyframe = _as_int(elem.attrib.get("keyframe"))
                        coords = tuple(
                            _as_float(elem.attrib.get(key)) for key in ("xtl", "ytl", "xbr", "ybr")
                        )
                        reason: str | None = None
                        if frame is None or any(value is None for value in coords):
                            reason = "missing/non-finite frame or coordinate"
                        else:
                            xtl, ytl, xbr, ybr = coords  # type: ignore[misc]
                            if xbr <= xtl or ybr <= ytl:
                                reason = "non-positive bbox area"
                            width, height = metadata.get("width"), metadata.get("height")
                            if reason is None and width is not None and height is not None:
                                tolerance = 1e-6
                                if (
                                    xtl < -tolerance
                                    or ytl < -tolerance
                                    or xbr > width + tolerance
                                    or ybr > height + tolerance
                                ):
                                    reason = "bbox outside declared image bounds"
                        if reason is not None:
                            label_invalid[label] += 1
                            counters["invalid_visible_bbox_elements"] += 1
                            if len(issues) < max_issue_examples:
                                issues.append(
                                    {
                                        "file": xml_path.name,
                                        "track_id": current_track.track_id,
                                        "label": label,
                                        "frame": elem.attrib.get("frame"),
                                        "reason": reason,
                                    }
                                )
                        else:
                            attrs = _attribute_map(elem)
                            association_raw = attrs.get("association_id")
                            motor_raw = attrs.get("motor_track_id")
                            association_id = _as_int(association_raw)
                            motor_track_id = _as_int(motor_raw)
                            if label == "rider":
                                association_box_values[association_raw or "MISSING"] += 1
                                current_track.association_values[association_raw or "MISSING"] += 1
                            if label == "motorcycle":
                                motor_box_values[motor_raw or "MISSING"] += 1
                                current_track.motor_values[motor_raw or "MISSING"] += 1
                            if label == "helmet" and "association_id" in attrs:
                                counters["helmet_valid_boxes_with_association_id"] += 1
                            if label == "no_helmet" and "association_id" in attrs:
                                counters["no_helmet_valid_boxes_with_association_id"] += 1
                            box = VisibleBox(
                                track_id=current_track.track_id,
                                label=label,
                                frame=int(frame),
                                keyframe=keyframe,
                                bbox=coords,  # type: ignore[arg-type]
                                association_id=association_id,
                                motor_track_id=motor_track_id,
                            )
                            label_valid[label] += 1
                            current_track.valid_frames.add(int(frame))
                            if keyframe == 1:
                                label_keyframe[label] += 1
                            elif keyframe == 0:
                                label_interpolated[label] += 1
                            else:
                                label_keyframe_unknown[label] += 1
                            frame_bucket = frames[int(frame)][label]
                            if current_track.track_id in frame_bucket:
                                counters["duplicate_track_frame_box_elements"] += 1
                            else:
                                frame_bucket[current_track.track_id] = box
                                label_unique_track_frame[label] += 1
                elem.clear()
            elif name in {"polygon", "polyline", "points", "ellipse", "cuboid", "skeleton", "mask"}:
                counters[f"non_box_shape_{name}"] += 1
                if current_track is not None:
                    label_nonbox_shapes[current_track.label][name] += 1
                elem.clear()
            elif name == "track":
                current_track = None
                elem.clear()
            elif name != "attribute":
                elem.clear()

            stack.pop()
    except ET.ParseError as exc:
        raise RideSafeAuditError(f"Malformed XML {xml_path}: {exc}") from exc

    start = metadata.get("start_frame")
    stop = metadata.get("stop_frame")
    metadata["original_frame_span_count"] = (
        stop - start + 1 if isinstance(start, int) and isinstance(stop, int) and stop >= start else None
    )
    metadata["observed_frames_with_valid_bbox"] = len(frames)
    return ParsedXml(
        file=xml_path.name,
        video_key=xml_path.stem,
        metadata=metadata,
        tracks=tracks,
        frames=frames,
        counters=counters,
        label_tracks=label_tracks,
        label_box_total=label_box_total,
        label_visible=label_visible,
        label_valid=label_valid,
        label_invalid=label_invalid,
        label_unique_track_frame=label_unique_track_frame,
        label_keyframe=label_keyframe,
        label_interpolated=label_interpolated,
        label_keyframe_unknown=label_keyframe_unknown,
        label_nonbox_shapes=label_nonbox_shapes,
        association_box_values=association_box_values,
        motor_box_values=motor_box_values,
        issues=issues,
    )


def _join_boxes(boxes: list[VisibleBox]) -> str:
    return ";".join(box.compact_bbox() for box in sorted(boxes, key=lambda item: item.track_id))


def _filtered_ordinal(metadata: dict[str, Any], frame: int) -> int | None:
    start = metadata.get("start_frame")
    step = metadata.get("frame_step")
    if not isinstance(start, int) or not isinstance(step, int) or step <= 0 or frame < start:
        return None
    delta = frame - start
    return delta // step if delta % step == 0 else None


def audit_ridesafe_xml_directory(
    xml_dir: str | Path,
    *,
    max_issue_examples: int = 100,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    root = Path(xml_dir)
    if not root.is_dir():
        raise RideSafeAuditError(f"XML directory does not exist: {root}")
    xml_files = sorted(root.glob("*.xml"), key=lambda item: item.name.casefold())
    if not xml_files:
        raise RideSafeAuditError(f"No XML files found in: {root}")

    label_tracks: Counter[str] = Counter()
    label_box_total: Counter[str] = Counter()
    label_visible: Counter[str] = Counter()
    label_valid: Counter[str] = Counter()
    label_invalid: Counter[str] = Counter()
    label_unique_track_frame: Counter[str] = Counter()
    label_keyframe: Counter[str] = Counter()
    label_interpolated: Counter[str] = Counter()
    label_keyframe_unknown: Counter[str] = Counter()
    label_tracks_with_valid_bbox: Counter[str] = Counter()
    label_tracks_without_valid_bbox: Counter[str] = Counter()
    label_nonbox_shapes: dict[str, Counter[str]] = defaultdict(Counter)
    label_frames: Counter[str] = Counter()
    global_counters: Counter[str] = Counter()
    association_box_values: Counter[str] = Counter()
    motor_box_values: Counter[str] = Counter()
    association_track_values: Counter[str] = Counter()
    motor_track_values: Counter[str] = Counter()
    candidates: list[dict[str, Any]] = []
    per_file: list[dict[str, Any]] = []
    issues: list[dict[str, Any]] = []
    rider_helmet_candidate_videos: set[str] = set()
    rider_helmet_candidate_groups: set[str] = set()
    rider_helmet_candidate_frames_by_video: dict[str, list[int]] = defaultdict(list)
    mode_counts: Counter[str] = Counter()
    filter_counts: Counter[str] = Counter()
    source_original_frames = 0
    declared_filtered_frames = 0
    observed_annotated_frames = 0

    for index, xml_path in enumerate(xml_files, start=1):
        parsed = parse_ridesafe_xml(xml_path, max_issue_examples=max_issue_examples)
        label_tracks.update(parsed.label_tracks)
        label_box_total.update(parsed.label_box_total)
        label_visible.update(parsed.label_visible)
        label_valid.update(parsed.label_valid)
        label_invalid.update(parsed.label_invalid)
        label_unique_track_frame.update(parsed.label_unique_track_frame)
        label_keyframe.update(parsed.label_keyframe)
        label_interpolated.update(parsed.label_interpolated)
        label_keyframe_unknown.update(parsed.label_keyframe_unknown)
        for label, shapes in parsed.label_nonbox_shapes.items():
            label_nonbox_shapes[label].update(shapes)
        global_counters.update(parsed.counters)
        association_box_values.update(parsed.association_box_values)
        motor_box_values.update(parsed.motor_box_values)
        if len(issues) < max_issue_examples:
            issues.extend(parsed.issues[: max_issue_examples - len(issues)])

        metadata = parsed.metadata
        if metadata.get("mode"):
            mode_counts[str(metadata["mode"])] += 1
        if metadata.get("frame_filter") is not None:
            filter_counts[str(metadata["frame_filter"])] += 1
        if isinstance(metadata.get("original_frame_span_count"), int):
            source_original_frames += int(metadata["original_frame_span_count"])
        if isinstance(metadata.get("job_size_filtered_frames"), int):
            declared_filtered_frames += int(metadata["job_size_filtered_frames"])
        observed_annotated_frames += len(parsed.frames)

        motor_tracks_by_id: dict[int, list[TrackSummary]] = defaultdict(list)
        rider_tracks: list[TrackSummary] = []
        for track in parsed.tracks.values():
            if track.valid_frames:
                label_tracks_with_valid_bbox[track.label] += 1
            else:
                label_tracks_without_valid_bbox[track.label] += 1
            if track.label == "rider":
                if not track.valid_frames:
                    global_counters["rider_tracks_without_valid_bbox"] += 1
                    continue
                status, value = track.consistent_id("association_id")
                association_track_values[status] += 1
                rider_tracks.append(track)
                if status == "MIXED":
                    global_counters["rider_tracks_mixed_association_id"] += 1
                elif status == "MISSING":
                    global_counters["rider_tracks_missing_association_id"] += 1
                elif status == "INVALID":
                    global_counters["rider_tracks_invalid_association_id"] += 1
                elif value == -1:
                    global_counters["rider_tracks_association_minus1"] += 1
                elif value is not None:
                    global_counters["rider_tracks_association_nonnegative"] += 1
            elif track.label == "motorcycle":
                if not track.valid_frames:
                    global_counters["motorcycle_tracks_without_valid_bbox"] += 1
                    continue
                status, value = track.consistent_id("motor_track_id")
                motor_track_values[status] += 1
                if status == "MIXED":
                    global_counters["motorcycle_tracks_mixed_motor_track_id"] += 1
                elif status == "MISSING":
                    global_counters["motorcycle_tracks_missing_motor_track_id"] += 1
                elif status == "INVALID":
                    global_counters["motorcycle_tracks_invalid_motor_track_id"] += 1
                elif value == -1:
                    global_counters["motorcycle_tracks_motor_id_minus1"] += 1
                elif value is not None:
                    global_counters["motorcycle_tracks_motor_id_nonnegative"] += 1
                    motor_tracks_by_id[value].append(track)

        for motor_id, track_list in motor_tracks_by_id.items():
            if len(track_list) > 1:
                global_counters["duplicate_motor_track_id_within_xml"] += 1
        for rider_track in rider_tracks:
            status, association_id = rider_track.consistent_id("association_id")
            if status in {"MISSING", "MIXED", "INVALID"} or association_id in {None, -1}:
                continue
            matching = motor_tracks_by_id.get(association_id, [])
            if matching:
                global_counters["rider_tracks_reference_existing_motor_id"] += 1
            if len(matching) == 1 and rider_track.valid_frames & matching[0].valid_frames:
                global_counters["rider_tracks_reference_motor_with_overlapping_frame"] += 1
            elif len(matching) > 1:
                global_counters["rider_tracks_ambiguous_duplicate_motor_id"] += 1
            else:
                global_counters["rider_tracks_unmatched_nonnegative_association"] += 1

        local_frame_flags: Counter[str] = Counter()
        for frame, labels in parsed.frames.items():
            for label, items in labels.items():
                if items:
                    label_frames[label] += 1
            motors = list(labels.get("motorcycle", {}).values())
            riders = list(labels.get("rider", {}).values())
            helmets = list(labels.get("helmet", {}).values())
            no_helmets = list(labels.get("no_helmet", {}).values())
            if motors:
                local_frame_flags["frames_with_motorcycle"] += 1
            if riders:
                local_frame_flags["frames_with_rider"] += 1
            if len(riders) >= 2:
                local_frame_flags["frames_with_multiple_riders"] += 1
            if helmets:
                local_frame_flags["frames_with_helmet"] += 1
            if no_helmets:
                local_frame_flags["frames_with_no_helmet"] += 1
            if helmets or no_helmets:
                local_frame_flags["frames_with_helmet_or_no_helmet"] += 1

            motors_by_id: dict[int, list[VisibleBox]] = defaultdict(list)
            for motor in motors:
                if motor.motor_track_id is not None and motor.motor_track_id != -1:
                    motors_by_id[motor.motor_track_id].append(motor)
            linked_groups: dict[str, list[VisibleBox]] = defaultdict(list)
            frame_has_link = False
            for rider in riders:
                if rider.association_id is None:
                    global_counters["rider_valid_boxes_missing_or_invalid_association"] += 1
                elif rider.association_id == -1:
                    global_counters["rider_valid_boxes_association_minus1"] += 1
                else:
                    global_counters["rider_valid_boxes_association_nonnegative"] += 1
                    matching = motors_by_id.get(rider.association_id, [])
                    if len(matching) == 1:
                        global_counters["rider_valid_boxes_exact_same_frame_motor_match"] += 1
                        linked_groups[matching[0].track_id].append(rider)
                        frame_has_link = True
                    elif len(matching) > 1:
                        global_counters["rider_valid_boxes_ambiguous_same_frame_motor_match"] += 1
                    else:
                        global_counters["rider_valid_boxes_unmatched_nonnegative_association"] += 1
            if frame_has_link:
                local_frame_flags["frames_with_exact_rider_motor_link"] += 1
            global_counters["linked_rider_motor_groups_in_frames"] += sum(
                1 for linked_riders in linked_groups.values() if linked_riders
            )

            if len(motors) == 1 and len(riders) == 1 and len(helmets) >= 1:
                motor = motors[0]
                linked_riders = linked_groups.get(motor.track_id, [])
                if len(linked_riders) == 1:
                    global_counters["single_rider_helmet_metadata_candidate_frames"] += 1
                    rider_helmet_candidate_videos.add(parsed.video_key)
                    rider_helmet_candidate_frames_by_video[parsed.video_key].append(frame)
                    rider_helmet_candidate_groups.add(
                        f"{parsed.video_key}|{motor.track_id}|{linked_riders[0].track_id}"
                    )
                    required_boxes = [motor, linked_riders[0], *helmets]
                    if all(item.keyframe == 1 for item in required_boxes):
                        global_counters[
                            "single_rider_helmet_all_manual_keyframe_frames"
                        ] += 1

            if len(motors) == 1 and len(helmets) >= 1:
                motor = motors[0]
                linked_riders = linked_groups.get(motor.track_id, [])
                if len(linked_riders) >= 2:
                    required_boxes = [motor, *linked_riders, *helmets]
                    manual_count = sum(item.keyframe == 1 for item in required_boxes)
                    interpolated_count = sum(item.keyframe == 0 for item in required_boxes)
                    unknown_keyframe_count = sum(
                        item.keyframe not in {0, 1} for item in required_boxes
                    )
                    rider_ids = sorted(item.track_id for item in linked_riders)
                    candidates.append(
                        {
                            "xml_file": parsed.file,
                            "video_key": parsed.video_key,
                            "original_frame_index": frame,
                            "filtered_frame_ordinal_zero_based": _filtered_ordinal(metadata, frame),
                            "frame_filter": metadata.get("frame_filter"),
                            "motorcycle_count": len(motors),
                            "motorcycle_track_id": motor.track_id,
                            "motor_track_id": motor.motor_track_id,
                            "motorcycle_bbox": motor.compact_bbox(),
                            "linked_rider_count": len(linked_riders),
                            "linked_rider_track_ids": ";".join(rider_ids),
                            "linked_rider_bboxes": _join_boxes(linked_riders),
                            "helmet_count": len(helmets),
                            "helmet_track_ids": ";".join(sorted(item.track_id for item in helmets)),
                            "helmet_bboxes": _join_boxes(helmets),
                            "no_helmet_count": len(no_helmets),
                            "no_helmet_track_ids": ";".join(
                                sorted(item.track_id for item in no_helmets)
                            ),
                            "no_helmet_bboxes": _join_boxes(no_helmets),
                            "rider_motor_link_basis": "association_id equals motor_track_id in same XML and frame",
                            "candidate_track_group": f"{parsed.video_key}|{motor.track_id}|{'-'.join(rider_ids)}",
                            "required_manual_keyframe_boxes": manual_count,
                            "required_interpolated_boxes": interpolated_count,
                            "required_unknown_keyframe_boxes": unknown_keyframe_count,
                            "all_required_boxes_manual_keyframes": interpolated_count == 0
                            and unknown_keyframe_count == 0,
                            "helmet_to_rider_link": "UNKNOWN_NO_DIRECT_ATTRIBUTE",
                            "driver_pillion_role": "UNKNOWN_CANDIDATE_ONLY",
                            "media_present": False,
                        }
                    )

        global_counters.update(local_frame_flags)
        per_file.append(
            {
                "xml_file": parsed.file,
                "video_key": parsed.video_key,
                **metadata,
                "track_count": len(parsed.tracks),
                "valid_bbox_count": sum(parsed.label_valid.values()),
                "candidate_frame_count": sum(1 for item in candidates if item["xml_file"] == parsed.file),
                **dict(local_frame_flags),
            }
        )
        if index % 10 == 0:
            print(f"Parsed {index}/{len(xml_files)} XML files", file=sys.stderr, flush=True)

    media_files = [
        item
        for item in root.parent.rglob("*")
        if item.is_file() and item.suffix.casefold() in MEDIA_EXTENSIONS
    ]
    media_stems = {item.stem.casefold() for item in media_files}
    for item in candidates:
        item["media_present"] = item["video_key"].casefold() in media_stems

    candidate_by_video: Counter[str] = Counter(item["video_key"] for item in candidates)
    candidate_frames_by_video: dict[str, list[int]] = defaultdict(list)
    for item in candidates:
        candidate_frames_by_video[item["video_key"]].append(item["original_frame_index"])
    video_priority = [
        {
            "video_key": video,
            "candidate_frame_count": count,
            "candidate_original_frames": sorted(set(candidate_frames_by_video[video])),
            "media_present": video.casefold() in media_stems,
        }
        for video, count in candidate_by_video.most_common()
    ]
    rider_helmet_video_priority = [
        {
            "video_key": video,
            "candidate_frame_count": len(frames),
            "candidate_original_frames": sorted(set(frames)),
            "media_present": video.casefold() in media_stems,
        }
        for video, frames in sorted(
            rider_helmet_candidate_frames_by_video.items(),
            key=lambda item: (-len(item[1]), item[0]),
        )
    ]
    candidate_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in candidates:
        candidate_groups[item["candidate_track_group"]].append(item)
    candidate_sequence_count = 0
    for items in candidate_groups.values():
        ordered = sorted(items, key=lambda value: value["original_frame_index"])
        previous: int | None = None
        for item in ordered:
            frame = int(item["original_frame_index"])
            step_match = re.search(r"(?:^|,)\s*step\s*=\s*(\d+)", str(item.get("frame_filter") or ""))
            step = int(step_match.group(1)) if step_match else None
            if previous is None or step is None or frame - previous != step:
                candidate_sequence_count += 1
            previous = frame

    labels = sorted(
        set(label_tracks)
        | set(label_box_total)
        | set(label_visible)
        | set(label_valid)
        | set(label_invalid)
    )
    class_statistics = [
        {
            "label": label,
            "track_count": label_tracks[label],
            "tracks_with_valid_bbox": label_tracks_with_valid_bbox[label],
            "tracks_without_valid_bbox": label_tracks_without_valid_bbox[label],
            "box_elements_total": label_box_total[label],
            "visible_box_elements_outside0": label_visible[label],
            "valid_bbox_elements": label_valid[label],
            "invalid_visible_bbox_elements": label_invalid[label],
            "unique_track_frame_boxes": label_unique_track_frame[label],
            "manual_keyframe_valid_boxes": label_keyframe[label],
            "interpolated_valid_boxes_keyframe0": label_interpolated[label],
            "unknown_keyframe_valid_boxes": label_keyframe_unknown[label],
            "unique_frames_with_label": label_frames[label],
            "polyline_elements": label_nonbox_shapes[label]["polyline"],
            "other_non_box_shape_elements": sum(
                count for shape, count in label_nonbox_shapes[label].items() if shape != "polyline"
            ),
        }
        for label in labels
    ]

    association_statistics: list[dict[str, Any]] = []
    for attribute, track_counts, box_counts in (
        ("association_id", association_track_values, association_box_values),
        ("motor_track_id", motor_track_values, motor_box_values),
    ):
        for value in sorted(set(track_counts) | set(box_counts), key=lambda item: (item not in {"-1", "MISSING", "MIXED", "INVALID"}, item)):
            association_statistics.append(
                {
                    "attribute": attribute,
                    "value": value,
                    "consistent_track_count": track_counts[value],
                    "valid_bbox_count": box_counts[value],
                }
            )

    nonnegative_boxes = global_counters["rider_valid_boxes_association_nonnegative"]
    exact_matches = global_counters["rider_valid_boxes_exact_same_frame_motor_match"]
    if nonnegative_boxes == 0 or exact_matches == 0:
        association_status = "UNKNOWN"
    elif exact_matches == nonnegative_boxes:
        association_status = "VERIFIED_EXACT_REFERENCE_FOR_ALL_NONNEGATIVE_RIDER_BOXES"
    else:
        association_status = "VERIFIED_WITH_UNMATCHED_OR_AMBIGUOUS_EXCEPTIONS"

    audit = {
        "schema_version": 1,
        "dataset": "RideSafe-400 candidate XML annotations",
        "status": "RESEARCH_ONLY_NOT_INTEGRATED",
        "xml_root": str(root.resolve()),
        "definitions": {
            "visible_box": "CVAT <box> with outside=0",
            "valid_bbox": "visible box with finite coordinates, positive area, and within declared image bounds",
            "unique_track_frame_box": "one valid box per XML track id and original frame index",
            "original_frame": "frame index in the source video coordinate system",
            "filtered_frame": "ordinal implied by CVAT frame_filter; never counted as an independent annotation",
            "exact_rider_motor_link": "rider association_id != -1 equals motorcycle motor_track_id in the same XML and frame",
            "candidate": "exactly one motorcycle, at least two exact-linked riders, and at least one helmet; role remains UNKNOWN",
        },
        "totals": {
            "xml_files": len(xml_files),
            "tracks": sum(label_tracks.values()),
            "box_elements_total": sum(label_box_total.values()),
            "visible_box_elements_outside0": sum(label_visible.values()),
            "valid_bbox_elements": sum(label_valid.values()),
            "invalid_visible_bbox_elements": sum(label_invalid.values()),
            "unique_track_frame_boxes": sum(label_unique_track_frame.values()),
            "source_original_frame_span_sum": source_original_frames,
            "declared_filtered_frame_count_sum": declared_filtered_frames,
            "observed_annotated_frame_count_sum": observed_annotated_frames,
            "media_files_present": len(media_files),
        },
        "frames": {
            "with_motorcycle": global_counters["frames_with_motorcycle"],
            "with_rider": global_counters["frames_with_rider"],
            "with_multiple_riders": global_counters["frames_with_multiple_riders"],
            "with_helmet": global_counters["frames_with_helmet"],
            "with_no_helmet": global_counters["frames_with_no_helmet"],
            "with_helmet_or_no_helmet": global_counters["frames_with_helmet_or_no_helmet"],
            "with_exact_rider_motor_link": global_counters["frames_with_exact_rider_motor_link"],
        },
        "association": {
            "status": association_status,
            "rider_tracks_association_minus1": global_counters["rider_tracks_association_minus1"],
            "rider_tracks_association_nonnegative": global_counters["rider_tracks_association_nonnegative"],
            "rider_tracks_missing_association_id": global_counters["rider_tracks_missing_association_id"],
            "rider_tracks_mixed_association_id": global_counters["rider_tracks_mixed_association_id"],
            "rider_tracks_invalid_association_id": global_counters["rider_tracks_invalid_association_id"],
            "rider_tracks_without_valid_bbox": global_counters["rider_tracks_without_valid_bbox"],
            "rider_tracks_reference_existing_motor_id": global_counters["rider_tracks_reference_existing_motor_id"],
            "rider_tracks_reference_motor_with_overlapping_frame": global_counters[
                "rider_tracks_reference_motor_with_overlapping_frame"
            ],
            "rider_tracks_unmatched_nonnegative_association": global_counters[
                "rider_tracks_unmatched_nonnegative_association"
            ],
            "rider_tracks_ambiguous_duplicate_motor_id": global_counters[
                "rider_tracks_ambiguous_duplicate_motor_id"
            ],
            "rider_valid_boxes_association_minus1": global_counters[
                "rider_valid_boxes_association_minus1"
            ],
            "rider_valid_boxes_association_nonnegative": nonnegative_boxes,
            "rider_valid_boxes_exact_same_frame_motor_match": exact_matches,
            "rider_valid_boxes_unmatched_nonnegative_association": global_counters[
                "rider_valid_boxes_unmatched_nonnegative_association"
            ],
            "rider_valid_boxes_ambiguous_same_frame_motor_match": global_counters[
                "rider_valid_boxes_ambiguous_same_frame_motor_match"
            ],
            "linked_rider_motor_groups_in_frames": global_counters[
                "linked_rider_motor_groups_in_frames"
            ],
            "motorcycle_tracks_motor_id_minus1": global_counters["motorcycle_tracks_motor_id_minus1"],
            "motorcycle_tracks_motor_id_nonnegative": global_counters[
                "motorcycle_tracks_motor_id_nonnegative"
            ],
            "motorcycle_tracks_without_valid_bbox": global_counters[
                "motorcycle_tracks_without_valid_bbox"
            ],
            "duplicate_motor_track_id_within_xml": global_counters[
                "duplicate_motor_track_id_within_xml"
            ],
            "minus1_policy": "NOT_A_VALID_LINK",
            "rider_track_id_policy": "NEVER_ASSUMED_TO_EQUAL_MOTORCYCLE_TRACK_ID",
        },
        "candidates": {
            "frame_count": len(candidates),
            "video_count": len(candidate_by_video),
            "unique_track_group_count": len(candidate_groups),
            "contiguous_sequence_count": candidate_sequence_count,
            "all_required_boxes_manual_keyframe_frame_count": sum(
                bool(item["all_required_boxes_manual_keyframes"]) for item in candidates
            ),
            "contains_interpolated_or_unknown_frame_count": sum(
                not bool(item["all_required_boxes_manual_keyframes"]) for item in candidates
            ),
            "role_status": "UNKNOWN_CANDIDATE_ONLY",
            "helmet_to_rider_link": "UNKNOWN_NO_DIRECT_ATTRIBUTE",
        },
        "helmet_role_linkage": {
            "helmet_valid_boxes_with_association_id": global_counters[
                "helmet_valid_boxes_with_association_id"
            ],
            "no_helmet_valid_boxes_with_association_id": global_counters[
                "no_helmet_valid_boxes_with_association_id"
            ],
            "direct_helmet_to_rider_link_status": "UNKNOWN_NO_DIRECT_ATTRIBUTE",
            "single_rider_helmet_metadata_candidate_frames": global_counters[
                "single_rider_helmet_metadata_candidate_frames"
            ],
            "single_rider_helmet_candidate_video_count": len(rider_helmet_candidate_videos),
            "single_rider_helmet_candidate_track_group_count": len(
                rider_helmet_candidate_groups
            ),
            "single_rider_helmet_all_manual_keyframe_frames": global_counters[
                "single_rider_helmet_all_manual_keyframe_frames"
            ],
            "video_priority": rider_helmet_video_priority,
        },
        "class_statistics": class_statistics,
        "association_statistics": association_statistics,
        "video_priority": video_priority,
        "metadata": {
            "mode_counts": dict(mode_counts),
            "frame_filter_counts": dict(filter_counts),
        },
        "quality": {
            "duplicate_track_frame_box_elements": global_counters[
                "duplicate_track_frame_box_elements"
            ],
            "non_box_shape_counts": {
                key.removeprefix("non_box_shape_"): value
                for key, value in sorted(global_counters.items())
                if key.startswith("non_box_shape_")
            },
            "non_box_shape_counts_by_label": {
                label: dict(sorted(shapes.items()))
                for label, shapes in sorted(label_nonbox_shapes.items())
            },
            "issues": issues,
        },
        "per_file": per_file,
    }
    return audit, class_statistics, association_statistics, candidates


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _format_int(value: int) -> str:
    return f"{value:,}".replace(",", ".")


def _write_markdown_report(path: Path, audit: dict[str, Any]) -> None:
    classes = {item["label"]: item for item in audit["class_statistics"]}
    association = audit["association"]
    frames = audit["frames"]
    totals = audit["totals"]
    candidates = audit["candidates"]
    helmet_role = audit["helmet_role_linkage"]
    lines = [
        "# RideSafe-400 — báo cáo khả thi cho TV1",
        "",
        "Phạm vi: audit read-only 100% XML hiện có; không tải video, không tích hợp dataset, không training. Trạng thái Roboflow v4 vẫn FROZEN/NO-GO.",
        "",
        "## 1. Phạm vi và cách đếm",
        "",
        f"- XML: **{_format_int(totals['xml_files'])}**; track: **{_format_int(totals['tracks'])}**.",
        f"- Tổng `<box>` trong track: **{_format_int(totals['box_elements_total'])}**; `outside=0`: **{_format_int(totals['visible_box_elements_outside0'])}**; bbox hợp lệ: **{_format_int(totals['valid_bbox_elements'])}**.",
        f"- Unique track–frame bbox: **{_format_int(totals['unique_track_frame_boxes'])}**. Đây là số dùng cho thống kê đối tượng theo frame; keyframe nội suy được báo riêng, không coi là track mới.",
        f"- Tổng span frame gốc khai báo: **{_format_int(totals['source_original_frame_span_sum'])}**; tổng frame sau filter do CVAT khai báo: **{_format_int(totals['declared_filtered_frame_count_sum'])}**; frame thực tế có bbox hợp lệ: **{_format_int(totals['observed_annotated_frame_count_sum'])}**.",
        f"- Media hiện có: **{_format_int(totals['media_files_present'])}**. Vì không có video/ảnh, mọi kết luận vai trò chỉ dừng ở metadata candidate.",
        "",
        "## 2. Thống kê class",
        "",
        "| Label | Tổng track | Track có bbox | Track chỉ shape/không bbox | Bbox hợp lệ | Keyframe thủ công | Bbox nội suy | Unique frame có label |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in audit["class_statistics"]:
        lines.append(
            f"| `{item['label']}` | {_format_int(item['track_count'])} | {_format_int(item['tracks_with_valid_bbox'])} | "
            f"{_format_int(item['tracks_without_valid_bbox'])} | "
            f"{_format_int(item['valid_bbox_elements'])} | {_format_int(item['manual_keyframe_valid_boxes'])} | "
            f"{_format_int(item['interpolated_valid_boxes_keyframe0'])} | {_format_int(item['unique_frames_with_label'])} |"
        )
    rider = classes.get("rider", {})
    helmet = classes.get("helmet", {})
    no_helmet = classes.get("no_helmet", {})
    lines.extend(
        [
            "",
            "## 3. Frame-level statistics",
            "",
            f"- Frame có motorcycle: **{_format_int(frames['with_motorcycle'])}**.",
            f"- Frame có rider: **{_format_int(frames['with_rider'])}**; nhiều rider: **{_format_int(frames['with_multiple_riders'])}**.",
            f"- Frame có helmet: **{_format_int(frames['with_helmet'])}**; no_helmet: **{_format_int(frames['with_no_helmet'])}**; một trong hai: **{_format_int(frames['with_helmet_or_no_helmet'])}**.",
            f"- Rider annotation hợp lệ: **{_format_int(rider.get('valid_bbox_elements', 0))}**; helmet: **{_format_int(helmet.get('valid_bbox_elements', 0))}**; no_helmet: **{_format_int(no_helmet.get('valid_bbox_elements', 0))}**.",
            "",
            "## 4. Association ID",
            "",
            f"Trạng thái: **{association['status']}**.",
            "",
            f"- Rider track `association_id=-1`: **{_format_int(association['rider_tracks_association_minus1'])}**; khác -1: **{_format_int(association['rider_tracks_association_nonnegative'])}**.",
            f"- Có **{_format_int(association['rider_tracks_without_valid_bbox'])}** rider track không có bbox hợp lệ (chủ yếu là polyline); các track này không bị diễn giải nhầm là thiếu association bbox.",
            f"- Rider track tham chiếu motor ID tồn tại: **{_format_int(association['rider_tracks_reference_existing_motor_id'])}**; có frame overlap: **{_format_int(association['rider_tracks_reference_motor_with_overlapping_frame'])}**.",
            f"- Rider bbox có association khác -1: **{_format_int(association['rider_valid_boxes_association_nonnegative'])}**; khớp motorcycle cùng frame: **{_format_int(association['rider_valid_boxes_exact_same_frame_motor_match'])}**.",
            f"- Rider bbox `association_id=-1`: **{_format_int(association['rider_valid_boxes_association_minus1'])}** và không được tính là liên kết.",
            f"- Frame có ít nhất một liên kết rider–motor exact: **{_format_int(frames['with_exact_rider_motor_link'])}**; linked group theo frame: **{_format_int(association['linked_rider_motor_groups_in_frames'])}**.",
            "",
            "Kết luận cơ chế: chỉ association khác -1 và khớp `motor_track_id` trong cùng XML/cùng frame được coi là bằng chứng liên kết. Track ID của rider không được dùng thay association ID.",
            "",
            "## 5. Khả năng tạo `rider_helmet`",
            "",
            f"Không có liên kết trực tiếp helmet→rider: số helmet bbox mang `association_id` là **{_format_int(helmet_role['helmet_valid_boxes_with_association_id'])}**, no_helmet bbox mang `association_id` là **{_format_int(helmet_role['no_helmet_valid_boxes_with_association_id'])}**.",
            "",
            f"Có **{_format_int(helmet_role['single_rider_helmet_metadata_candidate_frames'])} frame metadata candidate** thuộc **{_format_int(helmet_role['single_rider_helmet_candidate_video_count'])} video key** với đúng một motorcycle, đúng một rider liên kết exact và ít nhất một helmet; tương ứng **{_format_int(helmet_role['single_rider_helmet_candidate_track_group_count'])} nhóm track**. Trong đó **{_format_int(helmet_role['single_rider_helmet_all_manual_keyframe_frames'])}** frame có toàn bộ bbox bắt buộc là keyframe thủ công.",
            "",
            "Các frame này có tiềm năng tạo `rider_helmet` sau khi xem video/ảnh, nhưng XML một mình vẫn không chứng minh helmet thuộc rider đó.",
            "",
            "Video key ưu tiên cho `rider_helmet` (top 20 theo số frame candidate):",
            "",
            "| Video key | Candidate frames | Frame gốc đầu tiên |",
            "|---|---:|---|",
        ]
    )
    for item in helmet_role["video_priority"][:20]:
        frames_text = ", ".join(str(value) for value in item["candidate_original_frames"][:20])
        if len(item["candidate_original_frames"]) > 20:
            frames_text += ", …"
        lines.append(
            f"| `{item['video_key']}` | {_format_int(item['candidate_frame_count'])} | {frames_text} |"
        )
    lines.extend(
        [
            "",
            "## 6. Candidate nhiều người trên một xe",
            "",
            f"Có **{_format_int(candidates['frame_count'])} frame candidate** thuộc **{_format_int(candidates['video_count'])} video key**, tương ứng **{_format_int(candidates['unique_track_group_count'])} nhóm track** và **{_format_int(candidates['contiguous_sequence_count'])} chuỗi frame liên tục**, thỏa metadata: đúng một motorcycle, ít nhất hai rider cùng tham chiếu motor ID đó và ít nhất một helmet.",
            f"Trong đó **{_format_int(candidates['all_required_boxes_manual_keyframe_frame_count'])}** frame có toàn bộ bbox bắt buộc là keyframe thủ công; **{_format_int(candidates['contains_interpolated_or_unknown_frame_count'])}** frame chứa ít nhất một bbox nội suy/không rõ. Vì vậy 259 frame không được coi là 259 sự kiện độc lập.",
            "",
            "Đây không phải nhãn `pillion_helmet`: XML không có liên kết helmet→rider và không có thuộc tính driver/pillion. Không được dùng vị trí bbox để tự gán vai trò.",
            "",
            "### Video ưu tiên tải để xác minh thủ công",
            "",
            "| Video key (stem XML) | Candidate frames | Frame gốc cần xem |",
            "|---|---:|---|",
        ]
    )
    for item in audit["video_priority"]:
        frames_text = ", ".join(str(value) for value in item["candidate_original_frames"][:30])
        if len(item["candidate_original_frames"]) > 30:
            frames_text += ", …"
        lines.append(
            f"| `{item['video_key']}` | {_format_int(item['candidate_frame_count'])} | {frames_text} |"
        )
    if not audit["video_priority"]:
        lines.append("| Không có candidate | 0 | — |")
    lines.extend(
        [
            "",
            "Danh sách đầy đủ và bbox metadata nằm trong `reports/ridesafe_pillion_candidates.csv`. Extension/tên file video chính xác chưa có trong gói XML; cần đối chiếu manifest nguồn trước khi tải.",
            "",
            "## 7. Đánh giá khả năng sử dụng",
            "",
            "- **Không đủ cơ sở xác định trực tiếp `pillion_helmet` từ XML đơn lẻ.** Association liên kết rider với motorcycle, nhưng helmet không liên kết với rider và vai trò rider/pillion không được mã hóa.",
            "- RideSafe-400 **có tiềm năng làm nguồn bổ sung**, vì có track rider/motorcycle, helmet/no_helmet và candidate nhiều rider trên cùng motor. Cần video để xác minh vai trò và gán helmet cho đúng người.",
            "- **Không đề xuất làm nguồn chính ở trạng thái hiện tại**: không có media để kiểm chứng, chưa có nhãn driver/pillion trực tiếp và bbox nội suy không phải các mẫu độc lập.",
            "- Nếu tải video sau này, chỉ cần ưu tiên các video key trong bảng/candidate CSV, trích frame gốc được liệt kê, review thủ công và tạo manifest mới. Không mở lại audit Roboflow v4.",
            "",
            "## 8. Trạng thái TV1",
            "",
            "Audit này là nghiên cứu nguồn bổ sung. Không thay đổi `mapping_verified=false`, không normalization, không training/evaluation và không sửa TV2/TV3/TV4.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_audit_outputs(
    audit: dict[str, Any],
    class_statistics: list[dict[str, Any]],
    association_statistics: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
    *,
    audit_json: Path,
    class_csv: Path,
    association_csv: Path,
    candidate_csv: Path,
    report_md: Path,
) -> None:
    _write_json(audit_json, audit)
    _write_csv(
        class_csv,
        class_statistics,
        [
            "label",
            "track_count",
            "tracks_with_valid_bbox",
            "tracks_without_valid_bbox",
            "box_elements_total",
            "visible_box_elements_outside0",
            "valid_bbox_elements",
            "invalid_visible_bbox_elements",
            "unique_track_frame_boxes",
            "manual_keyframe_valid_boxes",
            "interpolated_valid_boxes_keyframe0",
            "unknown_keyframe_valid_boxes",
            "unique_frames_with_label",
            "polyline_elements",
            "other_non_box_shape_elements",
        ],
    )
    _write_csv(
        association_csv,
        association_statistics,
        ["attribute", "value", "consistent_track_count", "valid_bbox_count"],
    )
    _write_csv(
        candidate_csv,
        candidates,
        [
            "xml_file",
            "video_key",
            "original_frame_index",
            "filtered_frame_ordinal_zero_based",
            "frame_filter",
            "motorcycle_count",
            "motorcycle_track_id",
            "motor_track_id",
            "motorcycle_bbox",
            "linked_rider_count",
            "linked_rider_track_ids",
            "linked_rider_bboxes",
            "helmet_count",
            "helmet_track_ids",
            "helmet_bboxes",
            "no_helmet_count",
            "no_helmet_track_ids",
            "no_helmet_bboxes",
            "rider_motor_link_basis",
            "candidate_track_group",
            "required_manual_keyframe_boxes",
            "required_interpolated_boxes",
            "required_unknown_keyframe_boxes",
            "all_required_boxes_manual_keyframes",
            "helmet_to_rider_link",
            "driver_pillion_role",
            "media_present",
        ],
    )
    _write_markdown_report(report_md, audit)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Read-only audit for RideSafe CVAT XML annotations.")
    parser.add_argument("--xml-dir", type=Path, required=True)
    parser.add_argument("--audit-json", type=Path, default=Path("reports/ridesafe_xml_audit.json"))
    parser.add_argument(
        "--class-csv", type=Path, default=Path("reports/ridesafe_class_statistics.csv")
    )
    parser.add_argument(
        "--association-csv", type=Path, default=Path("reports/ridesafe_association_statistics.csv")
    )
    parser.add_argument(
        "--candidate-csv", type=Path, default=Path("reports/ridesafe_pillion_candidates.csv")
    )
    parser.add_argument(
        "--report-md", type=Path, default=Path("docs/ridesafe_feasibility_report.md")
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        audit, classes, associations, candidates = audit_ridesafe_xml_directory(args.xml_dir)
        write_audit_outputs(
            audit,
            classes,
            associations,
            candidates,
            audit_json=args.audit_json,
            class_csv=args.class_csv,
            association_csv=args.association_csv,
            candidate_csv=args.candidate_csv,
            report_md=args.report_md,
        )
    except RideSafeAuditError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(
        f"Audited {audit['totals']['xml_files']} XML files; "
        f"valid bboxes={audit['totals']['valid_bbox_elements']}; "
        f"candidate frames={audit['candidates']['frame_count']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
