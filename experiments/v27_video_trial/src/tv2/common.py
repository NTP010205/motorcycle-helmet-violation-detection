from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from pathlib import Path

NAMES = ['motorcycle', 'pillion_helmet', 'pillion_no_helmet', 'rider_helmet', 'rider_no_helmet']
HEAD_CLASSES = {'helmet': 0, 'no_helmet': 1}
SPLITS = ('train', 'val', 'test')
EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(temporary, path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_csv(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def normalized_names(raw):
    if isinstance(raw, dict):
        if sorted(int(k) for k in raw) != list(range(5)):
            raise ValueError('Dataset phải có đúng ID 0..4. Hãy remap nhãn trước.')
        names = [raw.get(i, raw.get(str(i))) for i in range(5)]
    else:
        names = raw
    if names != NAMES:
        raise ValueError(f'Mapping yêu cầu {NAMES}; nhận được {names}. Không tự đoán/remap nhãn.')
    return names


def read_yolo(path, width, height):
    boxes = []
    for line_number, line in enumerate(Path(path).read_text(encoding='utf-8-sig').splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(f'{path}:{line_number}: cần class xc yc w h (YOLO detection).')
        c, xc, yc, bw, bh = map(float, parts)
        if not all(math.isfinite(v) for v in (c, xc, yc, bw, bh)) or not c.is_integer() or not 0 <= c < 5:
            raise ValueError(f'{path}:{line_number}: class hoặc số không hợp lệ.')
        if not (0 <= xc <= 1 and 0 <= yc <= 1 and 0 < bw <= 1 and 0 < bh <= 1):
            raise ValueError(f'{path}:{line_number}: tọa độ YOLO phải được chuẩn hóa về [0,1].')
        box = [max(0., (xc-bw/2)*width), max(0., (yc-bh/2)*height),
               min(float(width), (xc+bw/2)*width), min(float(height), (yc+bh/2)*height)]
        if box[2] <= box[0] or box[3] <= box[1]:
            raise ValueError(f'{path}:{line_number}: hộp rỗng.')
        boxes.append({'class_id': int(c), 'bbox': box, 'line': line_number})
    return boxes


def crop_box(bbox, width, height, ratio=.42):
    if not 0 < ratio <= 1:
        raise ValueError('crop ratio phải thuộc (0,1].')
    x1, y1, x2, y2 = bbox
    return (max(0, int(x1)), max(0, int(y1)), min(width, math.ceil(x2)),
            min(height, math.ceil(y1 + (y2-y1)*ratio)))


def classification_metrics(targets, predictions):
    if len(targets) != len(predictions) or not targets:
        raise ValueError('Cần cặp nhãn/dự đoán không rỗng, cùng độ dài.')
    matrix = [[0, 0], [0, 0]]
    for true, pred in zip(targets, predictions):
        if true not in (0, 1) or pred not in (0, 1):
            raise ValueError('Nhãn phân loại phải là 0 hoặc 1.')
        matrix[true][pred] += 1
    per_class = {}
    for name, index in HEAD_CLASSES.items():
        tp = matrix[index][index]
        support = sum(matrix[index])
        predicted = sum(row[index] for row in matrix)
        p = tp/predicted if predicted else 0.
        r = tp/support if support else None
        f1 = 2*p*r/(p+r) if r is not None and p+r else (0. if support else None)
        per_class[name] = {'support': support, 'precision': p if support else None, 'recall': r, 'f1': f1}
    available = [v['f1'] for v in per_class.values() if v['f1'] is not None]
    return {'n': len(targets), 'accuracy': sum(matrix[i][i] for i in (0, 1))/len(targets),
            'macro_f1': sum(available)/len(available), 'per_class': per_class,
            'confusion_matrix': matrix, 'matrix_order': list(HEAD_CLASSES),
            'matrix_axes': 'rows=true, columns=predicted'}


def resolved_yolo_yaml(prepared, output):
    import yaml
    prepared = Path(prepared).resolve()
    info = read_json(prepared/'dataset.json')
    normalized_names(info['names'])
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(yaml.safe_dump({'path': str(prepared/'detection'),
                                     **{s: f'images/{s}' for s in SPLITS},
                                     'names': dict(enumerate(NAMES))}, sort_keys=False), encoding='utf-8')
    return output.resolve()
