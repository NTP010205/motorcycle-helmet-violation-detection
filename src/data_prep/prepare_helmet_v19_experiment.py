"""Prepare the strictly filtered V19 HELMET Smart Crop experiment.

This tool never edits the CVAT export or approved crop images. It copies only
accepted images/labels into a track-disjoint experimental YOLO dataset and
creates a Colab notebook. The resulting data is explicitly not production
training data.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import zipfile
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
OLD_EXPORT = ROOT / "data/raw/helmet_smart_crop_cvat_exports/task_2680938_annotations_2026_10_19_08_52_50_ultralytics yolo detection 1.0.zip"
UPDATED_EXPORT = ROOT / "data/raw/helmet_smart_crop_cvat_exports/task_2680938_annotations_UPDATED.zip"
IMAGES_DIR = ROOT / "reports/helmet_smart_crop_final/images"
V18_QA = ROOT / "reports/helmet_smart_crop_final/v18_qa/annotation_qa.json"
ATTRIBUTION = ROOT / "reports/helmet_smart_crop_final/ATTRIBUTION_AND_LICENSE.txt"
OUT = ROOT / "reports/helmet_smart_crop_experiment_v19"
DATASET_DIR = OUT / "dataset"
DATASET_ZIP = OUT / "helmet_smart_crop_experimental_yolo_v19.zip"
NOTEBOOK = OUT / "TV1_HELMET_YOLOv8m_Experimental_Colab.ipynb"

CLASS_NAMES = {
    0: "motorcycle",
    1: "pillion_helmet",
    2: "pillion_no_helmet",
    3: "rider_helmet",
    4: "rider_no_helmet",
}

EXCLUDED_TRACKS = {
    "Bago_urban/Bago_urban_45/_5ykaodtyx": (
        "UPDATED export contains only the two rider_helmet->rider_no_helmet "
        "changes; the two pillion_helmet boxes flagged by V18 remain class 1."
    ),
    "Bago_urban/Bago_urban_59/_x65x71zik": (
        "UPDATED export contains only the two pillion_helmet->pillion_no_helmet "
        "changes; the two rider_helmet boxes remain class 3, and the left-edge "
        "object in f050 has no documented resolution."
    ),
    "Mandalay_1/Mandalay_1_17/_c645fzvwc": (
        "P0 is encoded as pillion_no_helmet in both frames, but the dataset "
        "policy for P0 has not been explicitly approved."
    ),
}

# Five classes are present in train and val. Test has no rider_no_helmet because
# only two accepted independent tracks contain class 4; leaking either one into
# a third split would invalidate the experiment.
SPLIT_TRACKS = {
    "train": [
        "Bago_urban/Bago_urban_58/_umof2ggyl",
        "Mandalay_1/Mandalay_1_120/_4xglufs3m",
        "Mandalay_1/Mandalay_1_216/_ytkfc2kny",
        "Mandalay_2/Mandalay_2_68/_hm4p97gtr",
        "NyaungU_rural/NyaungU_rural_10/_a70gml214",
    ],
    "val": [
        "Mandalay_2/Mandalay_2_181/_er3c2wyxw",
        "NyaungU_rural/NyaungU_rural_26/_dbepqqa38",
    ],
    "test": [
        "Mandalay_2/Mandalay_2_47/_8tm4drmmr",
        "NyaungU_rural/NyaungU_rural_3/_8jufvdk7d",
    ],
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_label(text: str, source: str) -> list[tuple[int, tuple[float, ...]]]:
    records: list[tuple[int, tuple[float, ...]]] = []
    seen: set[tuple[int, tuple[float, ...]]] = set()
    for line_number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 5:
            raise ValueError(f"{source}:{line_number}: expected 5 fields")
        class_id = int(fields[0])
        coords = tuple(float(value) for value in fields[1:])
        if class_id not in CLASS_NAMES:
            raise ValueError(f"{source}:{line_number}: invalid class {class_id}")
        if not all(0.0 <= value <= 1.0 for value in coords):
            raise ValueError(f"{source}:{line_number}: coordinate outside [0,1]")
        if coords[2] <= 0.0 or coords[3] <= 0.0:
            raise ValueError(f"{source}:{line_number}: non-positive box size")
        record = (class_id, coords)
        if record in seen:
            raise ValueError(f"{source}:{line_number}: exact duplicate bbox")
        seen.add(record)
        records.append(record)
    return records


def notebook_cell(cell_type: str, source: str) -> dict:
    cell = {"cell_type": cell_type, "metadata": {}, "source": source.splitlines(True)}
    if cell_type == "code":
        cell.update({"execution_count": None, "outputs": []})
    return cell


def build_notebook() -> dict:
    cells = [
        notebook_cell(
            "markdown",
            """# TV1 HELMET V19 — YOLOv8m EXPERIMENTAL

Dataset này chỉ có 18 ảnh/9 track sau khi loại ba track có blocker. Checkpoint tạo ra là **EXPERIMENTAL**, không phải model production. Test không có ground truth `rider_no_helmet`; không được diễn giải metric test như metric đủ năm lớp.
""",
        ),
        notebook_cell(
            "code",
            """!pip install -q "ultralytics>=8.3.0,<9"

import ultralytics, torch
print('ultralytics:', ultralytics.__version__)
print('torch:', torch.__version__)
assert torch.cuda.is_available(), 'Bật GPU: Runtime > Change runtime type > T4 GPU'
print('GPU:', torch.cuda.get_device_name(0))
!nvidia-smi
""",
        ),
        notebook_cell(
            "markdown",
            """## Chuẩn bị dữ liệu

Upload `helmet_smart_crop_experimental_yolo_v19.zip` vào `MyDrive/TV1/`, sau đó chạy cell dưới đây.
""",
        ),
        notebook_cell(
            "code",
            """from google.colab import drive
drive.mount('/content/drive')

from pathlib import Path
import json, shutil, zipfile, yaml
from collections import Counter
from PIL import Image

ZIP_PATH = Path('/content/drive/MyDrive/TV1/helmet_smart_crop_experimental_yolo_v19.zip')
DATASET_ROOT = Path('/content/tv1_helmet_v19')
assert ZIP_PATH.is_file(), f'Không tìm thấy {ZIP_PATH}'
if DATASET_ROOT.exists():
    shutil.rmtree(DATASET_ROOT)
DATASET_ROOT.mkdir(parents=True)
with zipfile.ZipFile(ZIP_PATH) as archive:
    archive.extractall(DATASET_ROOT)
print('Extracted:', DATASET_ROOT)
""",
        ),
        notebook_cell(
            "markdown",
            """## Gate QA bắt buộc

Cell này dừng notebook nếu split rò rỉ track, thiếu cặp image/label, sai class, bbox ngoài `[0,1]`, bbox rỗng hoặc thống kê khác manifest đã khóa.
""",
        ),
        notebook_cell(
            "code",
            """manifest = json.loads((DATASET_ROOT / 'split_manifest.json').read_text(encoding='utf-8'))
schema = {int(k): v for k, v in manifest['class_names'].items()}
assert schema == {0:'motorcycle',1:'pillion_helmet',2:'pillion_no_helmet',3:'rider_helmet',4:'rider_no_helmet'}

track_sets = {s: set(manifest['splits'][s]['tracks']) for s in ('train','val','test')}
assert track_sets['train'].isdisjoint(track_sets['val'])
assert track_sets['train'].isdisjoint(track_sets['test'])
assert track_sets['val'].isdisjoint(track_sets['test'])

actual = {}
for split in ('train','val','test'):
    images = sorted((DATASET_ROOT / 'images' / split).glob('*.png'))
    labels = sorted((DATASET_ROOT / 'labels' / split).glob('*.txt'))
    assert {p.stem for p in images} == {p.stem for p in labels}
    counts = Counter()
    for image_path in images:
        with Image.open(image_path) as image:
            image.verify()
        seen = set()
        label_path = DATASET_ROOT / 'labels' / split / f'{image_path.stem}.txt'
        for line_no, line in enumerate(label_path.read_text().splitlines(), 1):
            if not line.strip():
                continue
            fields = line.split()
            assert len(fields) == 5
            cid = int(fields[0])
            coords = tuple(map(float, fields[1:]))
            assert cid in schema and all(0 <= x <= 1 for x in coords) and coords[2] > 0 and coords[3] > 0
            assert (cid, coords) not in seen
            seen.add((cid, coords))
            counts[cid] += 1
    expected = {int(k): v for k, v in manifest['splits'][split]['bbox_counts'].items()}
    assert dict(sorted(counts.items())) == expected, (split, counts, expected)
    actual[split] = {'images': len(images), 'tracks': len(track_sets[split]), 'bbox_counts': dict(counts)}
print(json.dumps(actual, indent=2))
assert actual['test']['bbox_counts'].get(4, 0) == 0
print('QA PASS. Lưu ý: test không support class 4 rider_no_helmet.')

data = yaml.safe_load((DATASET_ROOT/'data.yaml').read_text(encoding='utf-8'))
data['path'] = str(DATASET_ROOT)
COLAB_YAML = DATASET_ROOT / 'data_colab.yaml'
COLAB_YAML.write_text(yaml.safe_dump(data, sort_keys=False), encoding='utf-8')
print(COLAB_YAML.read_text())
""",
        ),
        notebook_cell(
            "markdown",
            """## Fine-tune YOLOv8m

Cấu hình này phục vụ kiểm tra kỹ thuật. `save_period=5` lưu checkpoint định kỳ. Đặt `RESUME=True` sau khi runtime bị ngắt và `last.pt` đã tồn tại trên Drive.
""",
        ),
        notebook_cell(
            "code",
            """from ultralytics import YOLO

RUN_ROOT = Path('/content/drive/MyDrive/TV1/runs')
RUN_NAME = 'helmet_v19_yolov8m_experimental'
RUN_DIR = RUN_ROOT / RUN_NAME
LAST = RUN_DIR / 'weights' / 'last.pt'
RESUME = False  # đổi thành True chỉ khi muốn tiếp tục run bị gián đoạn

if RESUME:
    assert LAST.is_file(), f'Không tìm thấy checkpoint resume: {LAST}'
    model = YOLO(str(LAST))
    train_results = model.train(resume=True)
else:
    model = YOLO('yolov8m.pt')
    train_results = model.train(
        data=str(COLAB_YAML), epochs=50, imgsz=960, batch=-1, device=0,
        workers=2, project=str(RUN_ROOT), name=RUN_NAME, exist_ok=True,
        save=True, save_period=5, patience=15, seed=42, deterministic=True,
        pretrained=True, cache=False, plots=True,
    )
print('Run directory:', RUN_DIR)
""",
        ),
        notebook_cell(
            "markdown",
            """Lệnh CLI tương đương:

```bash
yolo detect train model=yolov8m.pt data=/content/tv1_helmet_v19/data_colab.yaml epochs=50 imgsz=960 batch=-1 device=0 workers=2 project=/content/drive/MyDrive/TV1/runs name=helmet_v19_yolov8m_experimental exist_ok=True save_period=5 patience=15 seed=42 deterministic=True
```
""",
        ),
        notebook_cell(
            "markdown",
            """## Đánh giá val/test và lưu `best.pt`

Chỉ diễn giải metric của lớp có ground-truth support. Test chỉ hỗ trợ class 0–3; class 4 phải ghi là **N/A**, không phải 0 và không được dùng để kết luận chất lượng.
""",
        ),
        notebook_cell(
            "code",
            """import numpy as np

BEST = RUN_DIR / 'weights' / 'best.pt'
assert BEST.is_file(), f'Không tìm thấy {BEST}'
best_model = YOLO(str(BEST))

def evaluate(split):
    metrics = best_model.val(data=str(COLAB_YAML), split=split, imgsz=960, batch=-1, device=0, plots=True)
    support = {int(k): v for k, v in manifest['splits'][split]['bbox_counts'].items()}
    print(f'\\n{split.upper()} ground-truth support:')
    for cid, name in schema.items():
        print(f'  {cid} {name}: {support.get(cid, 0)}')
    print('Overall metrics reported by Ultralytics:', metrics.results_dict)
    print('Chỉ báo cáo per-class cho class có support > 0.')
    box = metrics.box
    for cid, name in schema.items():
        n = support.get(cid, 0)
        if n == 0:
            print(f'  {name}: N/A (no ground truth)')
            continue
        values = {}
        for attr in ('p', 'r', 'ap50', 'maps'):
            arr = np.asarray(getattr(box, attr, []))
            values[attr] = float(arr[cid]) if arr.size > cid else None
        print(f"  {name}: support={n}, precision={values['p']}, recall={values['r']}, mAP50={values['ap50']}, mAP50-95={values['maps']}")
    return metrics

val_metrics = evaluate('val')
test_metrics = evaluate('test')

CHECKPOINT_DIR = Path('/content/drive/MyDrive/TV1/checkpoints')
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
FINAL_BEST = CHECKPOINT_DIR / 'TV1_HELMET_V19_YOLOv8m_EXPERIMENTAL_best.pt'
shutil.copy2(BEST, FINAL_BEST)
print('Saved EXPERIMENTAL checkpoint:', FINAL_BEST)
""",
        ),
        notebook_cell(
            "markdown",
            """## Handover TV1

1. Tải `TV1_HELMET_V19_YOLOv8m_EXPERIMENTAL_best.pt` từ Drive.
2. Lưu riêng dưới tên có hậu tố `EXPERIMENTAL`; không ghi đè model production.
3. Chỉ đổi đường dẫn weights trong cấu hình thử nghiệm của TV1. Không thay đổi API `detect(frame)`.
4. Ghi lại version Ultralytics, GPU, split support và metric thật từ notebook.
5. Không mở gate production từ kết quả 18 ảnh/9 track.
""",
        ),
    ]
    return {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"name": NOTEBOOK.name, "provenance": []},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.x"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    for required in (OLD_EXPORT, UPDATED_EXPORT, IMAGES_DIR, V18_QA, ATTRIBUTION):
        if not required.exists():
            raise FileNotFoundError(required)

    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {OUT}")

    old_hash = sha256(OLD_EXPORT)
    updated_hash = sha256(UPDATED_EXPORT)
    if old_hash == updated_hash:
        raise ValueError("UPDATED export is byte-identical to V18")

    qa = json.loads(V18_QA.read_text(encoding="utf-8"))
    details = {item["image"]: item for item in qa["image_details"]}
    all_tracks = {item["track_key"] for item in qa["image_details"]}
    included_tracks = {track for tracks in SPLIT_TRACKS.values() for track in tracks}
    if included_tracks & EXCLUDED_TRACKS.keys():
        raise ValueError("An excluded track is present in a split")
    if included_tracks | EXCLUDED_TRACKS.keys() != all_tracks:
        raise ValueError("Split/exclusion coverage does not match the 12 audited tracks")
    for first, second in (("train", "val"), ("train", "test"), ("val", "test")):
        if set(SPLIT_TRACKS[first]) & set(SPLIT_TRACKS[second]):
            raise ValueError(f"Track leakage between {first} and {second}")

    with zipfile.ZipFile(UPDATED_EXPORT) as archive:
        label_entries = {
            Path(name).stem: name
            for name in archive.namelist()
            if name.startswith("labels/train/") and name.endswith(".txt")
        }
        if len(label_entries) != 24:
            raise ValueError(f"Expected 24 label files, found {len(label_entries)}")

        parsed: dict[str, list[tuple[int, tuple[float, ...]]]] = {}
        label_texts: dict[str, str] = {}
        for image_name in details:
            stem = Path(image_name).stem
            if stem not in label_entries:
                raise ValueError(f"Missing label for {image_name}")
            text = archive.read(label_entries[stem]).decode("utf-8")
            parsed[image_name] = parse_label(text, label_entries[stem])
            label_texts[image_name] = text

    OUT.mkdir(parents=True)
    DATASET_DIR.mkdir()
    split_manifest: dict = {
        "status": "EXPERIMENTAL_ONLY",
        "source_export": str(UPDATED_EXPORT.relative_to(ROOT)).replace("\\", "/"),
        "source_export_sha256": updated_hash,
        "v18_export_sha256": old_hash,
        "class_names": CLASS_NAMES,
        "excluded_tracks": EXCLUDED_TRACKS,
        "splits": {},
        "limitations": [
            "Only 18 images from 9 independent tracks are included.",
            "Test has no rider_no_helmet ground-truth support.",
            "Frames from the same track are kept in one split, but this is not an independent camera/site benchmark.",
            "Any checkpoint produced from this dataset is EXPERIMENTAL, not production-ready.",
        ],
    }

    total_counts: Counter[int] = Counter()
    total_images = 0
    for split, tracks in SPLIT_TRACKS.items():
        image_dir = DATASET_DIR / "images" / split
        label_dir = DATASET_DIR / "labels" / split
        image_dir.mkdir(parents=True)
        label_dir.mkdir(parents=True)
        images = sorted(name for name, item in details.items() if item["track_key"] in tracks)
        counts: Counter[int] = Counter()
        for image_name in images:
            source_image = IMAGES_DIR / image_name
            if not source_image.is_file():
                raise FileNotFoundError(source_image)
            shutil.copy2(source_image, image_dir / image_name)
            (label_dir / f"{Path(image_name).stem}.txt").write_text(
                label_texts[image_name], encoding="utf-8", newline="\n"
            )
            counts.update(class_id for class_id, _ in parsed[image_name])
        split_manifest["splits"][split] = {
            "tracks": tracks,
            "images": images,
            "image_count": len(images),
            "track_count": len(tracks),
            "bbox_counts": dict(sorted(counts.items())),
            "bbox_total": sum(counts.values()),
        }
        total_counts.update(counts)
        total_images += len(images)

    if total_images != 18 or sum(total_counts.values()) != 73:
        raise ValueError(f"Unexpected accepted totals: images={total_images}, boxes={sum(total_counts.values())}")
    if set(split_manifest["splits"]["train"]["bbox_counts"]) != set(CLASS_NAMES):
        raise ValueError("Training split does not cover all five classes")
    if set(split_manifest["splits"]["val"]["bbox_counts"]) != set(CLASS_NAMES):
        raise ValueError("Validation split does not cover all five classes")
    if split_manifest["splits"]["test"]["bbox_counts"].get(4, 0):
        raise ValueError("Expected no class-4 support in test")

    data_yaml = """# EXPERIMENTAL ONLY — 18 images / 9 independent tracks
path: .
train: images/train
val: images/val
test: images/test
names:
  0: motorcycle
  1: pillion_helmet
  2: pillion_no_helmet
  3: rider_helmet
  4: rider_no_helmet
"""
    (DATASET_DIR / "data.yaml").write_text(data_yaml, encoding="utf-8", newline="\n")
    (DATASET_DIR / "split_manifest.json").write_text(
        json.dumps(split_manifest, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n"
    )
    shutil.copy2(ATTRIBUTION, DATASET_DIR / ATTRIBUTION.name)
    (DATASET_DIR / "README_EXPERIMENTAL.md").write_text(
        "# EXPERIMENTAL dataset only\n\n"
        "This package contains 18 approved crop images from 9 track-disjoint groups. "
        "It excludes two incompletely corrected Bago tracks and one unresolved P0 track. "
        "The test split has no rider_no_helmet support. Do not use its checkpoint as a "
        "production model. See split_manifest.json for exact provenance and limitations.\n",
        encoding="utf-8",
        newline="\n",
    )

    with zipfile.ZipFile(DATASET_ZIP, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(DATASET_DIR.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(DATASET_DIR).as_posix())

    NOTEBOOK.write_text(
        json.dumps(build_notebook(), indent=1, ensure_ascii=False), encoding="utf-8", newline="\n"
    )

    with zipfile.ZipFile(DATASET_ZIP) as archive:
        names = archive.namelist()
        if len([name for name in names if name.startswith("images/") and name.endswith(".png")]) != 18:
            raise ValueError("Dataset ZIP does not contain 18 images")
        if len([name for name in names if name.startswith("labels/") and name.endswith(".txt")]) != 18:
            raise ValueError("Dataset ZIP does not contain 18 labels")
        if len(names) != len(set(names)):
            raise ValueError("Dataset ZIP contains duplicate paths")

    summary = {
        "decision": "GO_EXPERIMENTAL_ONLY",
        "production_decision": "NO_GO",
        "v18_sha256": old_hash,
        "updated_sha256": updated_hash,
        "updated_differs_from_v18": old_hash != updated_hash,
        "updated_export_images": 24,
        "updated_export_bboxes": sum(len(items) for items in parsed.values()),
        "updated_export_class_counts": dict(
            sorted(Counter(class_id for items in parsed.values() for class_id, _ in items).items())
        ),
        "included_images": total_images,
        "included_tracks": len(included_tracks),
        "included_bboxes": sum(total_counts.values()),
        "included_class_counts": dict(sorted(total_counts.items())),
        "excluded_tracks": EXCLUDED_TRACKS,
        "dataset_zip": str(DATASET_ZIP.relative_to(ROOT)).replace("\\", "/"),
        "dataset_zip_sha256": sha256(DATASET_ZIP),
        "notebook": str(NOTEBOOK.relative_to(ROOT)).replace("\\", "/"),
        "notebook_sha256": sha256(NOTEBOOK),
        "split_manifest": split_manifest["splits"],
    }
    (OUT / "qa_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
