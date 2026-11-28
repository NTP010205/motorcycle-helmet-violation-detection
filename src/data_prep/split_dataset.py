from __future__ import annotations

import argparse
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .common import (
    Annotation,
    DataValidationError,
    file_sha256,
    parse_annotation_file,
    read_json,
    stable_json_sha256,
    write_json,
)


SPLIT_NAMES = ("train", "val", "test")


def _target_counts(total: int, ratios: tuple[float, float, float]) -> dict[str, int]:
    raw = [total * ratio for ratio in ratios]
    counts = [int(value) for value in raw]
    remainder = total - sum(counts)
    order = sorted(range(3), key=lambda index: (raw[index] - counts[index], -index), reverse=True)
    for index in order[:remainder]:
        counts[index] += 1
    nonzero = [index for index, ratio in enumerate(ratios) if ratio > 0]
    if total >= len(nonzero):
        for empty_index in (index for index in nonzero if counts[index] == 0):
            donors = [index for index in nonzero if counts[index] > 1]
            if not donors:
                break
            donor = max(donors, key=lambda index: (counts[index], ratios[index], -index))
            counts[donor] -= 1
            counts[empty_index] += 1
    return dict(zip(SPLIT_NAMES, counts, strict=True))


def split_videos(
    video_ids: list[int],
    annotations: list[Annotation],
    *,
    seed: int = 42,
    ratios: tuple[float, float, float] = (0.8, 0.1, 0.1),
    groups: dict[int, str] | None = None,
) -> dict[str, list[int]]:
    """Deterministic greedy video/group split with a lightweight rare-class balance penalty."""
    if not video_ids or len(set(video_ids)) != len(video_ids):
        raise DataValidationError("video_ids must be a non-empty list without duplicates")
    if any(ratio < 0 for ratio in ratios) or abs(sum(ratios) - 1.0) > 1e-9:
        raise DataValidationError("Split ratios must be non-negative and sum to 1")
    unknown_annotation_ids = sorted({row.video_id for row in annotations} - set(video_ids))
    if unknown_annotation_ids:
        raise DataValidationError(f"Annotations reference unknown video ids: {unknown_annotation_ids}")

    by_video: dict[int, Counter[int]] = defaultdict(Counter)
    for row in annotations:
        by_video[row.video_id][row.class_id] += 1
    total_per_class = sum(by_video.values(), Counter())

    group_members: dict[str, list[int]] = defaultdict(list)
    for video_id in video_ids:
        group_key = (groups or {}).get(video_id, f"video:{video_id}")
        group_members[str(group_key)].append(video_id)
    units: list[tuple[str, list[int], Counter[int]]] = []
    for key, members in group_members.items():
        counts = Counter()
        for video_id in members:
            counts.update(by_video[video_id])
        units.append((key, sorted(members), counts))

    rng = random.Random(seed)
    rng.shuffle(units)
    units.sort(
        key=lambda item: (
            -sum((count / max(total_per_class[class_id], 1)) for class_id, count in item[2].items()),
            -sum(item[2].values()),
        )
    )
    targets = _target_counts(len(video_ids), ratios)
    class_targets = {
        split: {class_id: total * ratios[index] for class_id, total in total_per_class.items()}
        for index, split in enumerate(SPLIT_NAMES)
    }
    assigned: dict[str, list[int]] = {name: [] for name in SPLIT_NAMES}
    assigned_classes: dict[str, Counter[int]] = {name: Counter() for name in SPLIT_NAMES}

    for _key, members, counts in units:
        candidates: list[tuple[float, str]] = []
        for split in SPLIT_NAMES:
            new_size = len(assigned[split]) + len(members)
            capacity_penalty = max(0, new_size - targets[split]) * 1000.0
            size_penalty = abs(new_size - targets[split]) / max(targets[split], 1)
            class_penalty = 0.0
            for class_id, count in counts.items():
                target = class_targets[split].get(class_id, 0.0)
                after = assigned_classes[split][class_id] + count
                rarity_weight = 1.0 / max(total_per_class[class_id], 1)
                class_penalty += abs(after - target) * rarity_weight
            candidates.append((capacity_penalty + size_penalty + class_penalty, split))
        _, chosen = min(candidates, key=lambda item: (item[0], SPLIT_NAMES.index(item[1])))
        assigned[chosen].extend(members)
        assigned_classes[chosen].update(counts)

    for values in assigned.values():
        values.sort()
    validate_split(assigned, expected_video_ids=set(video_ids))
    return assigned


def validate_split(splits: dict[str, list[int]], expected_video_ids: set[int] | None = None) -> None:
    if set(splits) != set(SPLIT_NAMES):
        raise DataValidationError(f"Expected split keys {SPLIT_NAMES}, got {sorted(splits)}")
    sets = {name: set(values) for name, values in splits.items()}
    for index, left in enumerate(SPLIT_NAMES):
        for right in SPLIT_NAMES[index + 1 :]:
            overlap = sorted(sets[left] & sets[right])
            if overlap:
                raise DataValidationError(f"Video overlap between {left} and {right}: {overlap}")
    combined = set().union(*sets.values())
    if expected_video_ids is not None and combined != expected_video_ids:
        raise DataValidationError(
            f"Split coverage mismatch; missing={sorted(expected_video_ids - combined)}, "
            f"unexpected={sorted(combined - expected_video_ids)}"
        )


def split_statistics(splits: dict[str, list[int]], annotations: list[Annotation]) -> dict[str, Any]:
    split_for_video = {video_id: split for split, ids in splits.items() for video_id in ids}
    counts: dict[str, Counter[int]] = {name: Counter() for name in SPLIT_NAMES}
    for row in annotations:
        counts[split_for_video[row.video_id]][row.class_id] += 1
    videos_per_class: dict[int, set[int]] = defaultdict(set)
    for row in annotations:
        videos_per_class[row.class_id].add(row.video_id)
    return {
        "video_counts": {name: len(splits[name]) for name in SPLIT_NAMES},
        "object_counts_by_class": {name: dict(sorted(counts[name].items())) for name in SPLIT_NAMES},
        "rare_class_warnings": [
            f"Class {class_id} occurs in only {len(ids)} video(s); all non-empty splits may be impossible"
            for class_id, ids in sorted(videos_per_class.items())
            if len(ids) < len(SPLIT_NAMES)
        ],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Create deterministic video-level train/val/test splits.")
    parser.add_argument("--manifest", type=Path, required=True, help="Audit JSON containing the videos list")
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--schema")
    parser.add_argument("--groups", type=Path, help="Optional JSON mapping video_id to camera/location group")
    parser.add_argument("--dataset-version", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ratios", nargs=3, type=float, default=(0.8, 0.1, 0.1), metavar=("TRAIN", "VAL", "TEST"))
    parser.add_argument("--output", type=Path, default=Path("data/splits.json"))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    manifest = read_json(args.manifest)
    videos = manifest.get("videos") or []
    video_ids = [int(item["video_id"]) for item in videos]
    annotations, _ = parse_annotation_file(args.annotations, schema=args.schema)
    group_map = None
    if args.groups:
        raw_groups = read_json(args.groups)
        group_map = {int(key): str(value) for key, value in raw_groups.items()}
    ratios = tuple(args.ratios)
    splits = split_videos(video_ids, annotations, seed=args.seed, ratios=ratios, groups=group_map)
    stats = split_statistics(splits, annotations)
    payload = {
        "schema_version": 1,
        "status": "READY",
        "dataset_version": args.dataset_version,
        "seed": args.seed,
        "ratios": dict(zip(SPLIT_NAMES, ratios, strict=True)),
        "split_method": "video-level deterministic greedy rare-class balancing",
        "grouped": bool(group_map),
        **splits,
        "statistics": stats,
        "fingerprints": {
            "video_manifest_sha256": stable_json_sha256(videos),
            "annotation_sha256": file_sha256(args.annotations),
        },
    }
    write_json(args.output, payload)
    print(f"Wrote video-level split to {args.output}: {stats['video_counts']}")
    for warning in stats["rare_class_warnings"]:
        print(f"WARNING: {warning}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
