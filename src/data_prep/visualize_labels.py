from __future__ import annotations

import argparse
import random
from pathlib import Path

import cv2
import yaml

from .common import DataValidationError
from .validate_dataset import IMAGE_EXTENSIONS, validate_yolo_line


COLORS = ((0, 200, 0), (255, 160, 0), (0, 0, 255), (255, 0, 255), (0, 200, 255))


def render_previews(dataset_dir: str | Path, output_dir: str | Path, *, count: int = 20, seed: int = 42) -> list[Path]:
    root = Path(dataset_dir)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    with (root / "data.yaml").open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    names = {int(key): str(value) for key, value in (config.get("names") or {}).items()}
    candidates = [
        (split, image)
        for split in ("train", "val", "test")
        for image in (root / "images" / split).iterdir()
        if image.suffix.casefold() in IMAGE_EXTENSIONS
    ]
    if not candidates:
        raise DataValidationError("Dataset has no images to preview")
    rng = random.Random(seed)
    selected = rng.sample(candidates, min(count, len(candidates)))
    outputs: list[Path] = []
    for split, image_path in selected:
        image = cv2.imread(str(image_path))
        if image is None:
            raise DataValidationError(f"Unreadable image: {image_path}")
        height, width = image.shape[:2]
        label_path = root / "labels" / split / f"{image_path.stem}.txt"
        for line in label_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            class_id, (xc, yc, bw, bh) = validate_yolo_line(line, len(names))
            x1 = int(round((xc - bw / 2) * width))
            y1 = int(round((yc - bh / 2) * height))
            x2 = int(round((xc + bw / 2) * width))
            y2 = int(round((yc + bh / 2) * height))
            color = COLORS[class_id % len(COLORS)]
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
            cv2.putText(image, names[class_id], (x1, max(18, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
        destination = output / f"{split}_{image_path.name}"
        if not cv2.imwrite(str(destination), image):
            raise OSError(f"Could not write preview: {destination}")
        outputs.append(destination)
    return outputs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Render deterministic YOLO label previews for manual QA.")
    parser.add_argument("--dataset", type=Path, default=Path("data/yolo_roboflow_v4"))
    parser.add_argument("--output", type=Path, default=Path("reports/previews"))
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.count < 1:
        raise DataValidationError("--count must be positive")
    outputs = render_previews(args.dataset, args.output, count=args.count, seed=args.seed)
    print(f"Wrote {len(outputs)} private QA previews to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
