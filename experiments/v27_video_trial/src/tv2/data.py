from __future__ import annotations

import argparse
import csv
import hashlib
import os
import re
import shutil
from collections import Counter
from pathlib import Path

import yaml
from PIL import Image, ImageDraw

from .common import (EXTENSIONS, NAMES, SPLITS, crop_box, normalized_names, read_yolo,
                     sha256, write_csv, write_json)


def make_manifest(data_yaml, output, group_regex=None):
    data_yaml, output = Path(data_yaml).resolve(), Path(output).resolve()
    config = yaml.safe_load(data_yaml.read_text(encoding='utf-8-sig'))
    normalized_names(config.get('names'))
    root = Path(config.get('path') or '.')
    if not root.is_absolute():
        root = (data_yaml.parent/root).resolve()
    pattern = re.compile(group_regex) if group_regex else None
    if pattern and not pattern.groups:
        raise ValueError('--group-regex phải có nhóm bắt (...), ví dụ ^(video_[0-9]+)_')
    rows = []
    for split in SPLITS:
        if split not in config:
            raise ValueError(f'YAML thiếu {split}; cần thống nhất tập độc lập với TV1.')
        entries = config[split] if isinstance(config[split], list) else [config[split]]
        paths = []
        for entry in entries:
            source = Path(entry)
            source = source if source.is_absolute() else root/source
            if source.is_dir():
                paths.extend(p for p in source.rglob('*') if p.suffix.lower() in EXTENSIONS)
            elif source.suffix.lower() == '.txt' and source.is_file():
                for line in source.read_text(encoding='utf-8-sig').splitlines():
                    if line.strip():
                        item = Path(line.strip())
                        paths.append(item if item.is_absolute() else source.parent/item)
            else:
                raise ValueError(f'Không có thư mục/list ảnh: {source}')
        if not paths:
            raise ValueError(f'Tập {split} không có ảnh.')
        for image in sorted(set(p.resolve() for p in paths)):
            parts = list(image.parts)
            if 'images' not in parts:
                raise ValueError(f'{image}: cần thư mục images/ tương ứng labels/, hoặc tự lập CSV theo mẫu.')
            idx = max(i for i, p in enumerate(parts) if p == 'images')
            parts[idx] = 'labels'
            label = Path(*parts).with_suffix('.txt')
            match = pattern.search(image.stem) if pattern else None
            rows.append({'image': Path(os.path.relpath(image, output.parent)).as_posix(),
                         'label': Path(os.path.relpath(label, output.parent)).as_posix(),
                         'group_id': match.group(1) if match else '', 'split': split})
    write_csv(output, rows)
    print(f'Đã tạo {output}: {len(rows)} ảnh; {sum(not r["group_id"] for r in rows)} group_id cần điền.')
    return rows


def read_manifest(path):
    path = Path(path).resolve()
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        if not {'image', 'label', 'group_id', 'split'}.issubset(reader.fieldnames or []):
            raise ValueError('CSV cần các cột image,label,group_id,split.')
        rows = list(reader)
    if not rows:
        raise ValueError('Manifest rỗng.')
    for row in rows:
        for key in ('image', 'label', 'group_id', 'split'):
            row[key] = (row.get(key) or '').strip()
        if row['split'] not in SPLITS or not row['group_id']:
            raise ValueError(f'Điền group_id và split train/val/test: {row}')
        for key in ('image', 'label'):
            if not row[key]:
                raise ValueError(f'Thiếu {key}: {row}')
            row[key] = (path.parent/row[key]).resolve()
            if not row[key].is_file():
                raise FileNotFoundError(f'Thiếu {key}: {row[key]}. Ảnh âm tính cần file nhãn rỗng rõ ràng.')
    return rows


def validate_manifest(path):
    rows = read_manifest(path)
    groups, hashes, pixels, sources = {}, {}, {}, set()
    for row in rows:
        image, split, group = row['image'], row['split'], row['group_id']
        if image in sources:
            raise ValueError(f'Ảnh xuất hiện hai lần trong manifest: {image}')
        sources.add(image)
        if group in groups and groups[group] != split:
            raise ValueError(f'Rò rỉ dữ liệu: group {group} nằm ở nhiều tập.')
        groups[group] = split
        digest = sha256(image)
        with Image.open(image) as im:
            if im.getexif().get(274, 1) != 1:
                raise ValueError(f'{image}: cần chuẩn hóa EXIF orientation và nhãn trước.')
            rgb = im.convert('RGB')
            pixel_hash = hashlib.sha256(str(rgb.size).encode()+rgb.tobytes()).hexdigest()
            row['size'] = rgb.size
        for lookup, key in ((hashes, digest), (pixels, pixel_hash)):
            if key in lookup and lookup[key] != split:
                raise ValueError(f'Rò rỉ dữ liệu: ảnh trùng nội dung giữa các tập: {image}')
            lookup[key] = split
        row['image_sha256'] = digest
        row['label_sha256'] = sha256(row['label'])
        row['boxes'] = read_yolo(row['label'], *row['size'])
    if set(groups.values()) != set(SPLITS):
        raise ValueError('Cần ít nhất một group riêng cho mỗi tập train, val, test.')
    return rows


def contact_sheet(root, crops, split):
    selected = []
    for label in ('helmet', 'no_helmet'):
        selected += [r for r in crops if r['split'] == split and r['class_name'] == label][:24]
    if not selected:
        return
    canvas = Image.new('RGB', (6*170, ((len(selected)+5)//6)*150), '#f0f2f5')
    draw = ImageDraw.Draw(canvas)
    for i, row in enumerate(selected):
        x, y = (i % 6)*170, (i//6)*150
        with Image.open(root/row['crop']) as source:
            thumb = source.convert('RGB')
            thumb.thumbnail((160, 110))
            canvas.paste(thumb, (x+(170-thumb.width)//2, y+4))
        draw.text((x+5, y+116), row['class_name'], fill='black')
        draw.text((x+5, y+132), Path(row['crop']).stem[-22:], fill='black')
    canvas.save(root/f'preview_{split}.jpg', quality=90)


def prepare(manifest, output, ratio=.42, min_size=12, head_exclusions=None):
    if not 0 < ratio <= 1 or min_size < 1:
        raise ValueError('ratio trong (0,1], min-size >= 1.')
    output = Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'{output} đã có dữ liệu. Chọn thư mục mới để tránh trộn kết quả.')
    rows = validate_manifest(manifest)
    exclusions = {}
    if head_exclusions:
        ep = Path(head_exclusions).resolve()
        valid = {(r['image'], b['line']) for r in rows for b in r['boxes'] if b['class_id']}
        with ep.open(encoding='utf-8-sig', newline='') as stream:
            reader = csv.DictReader(stream)
            if not {'image', 'label_line', 'reason'}.issubset(reader.fieldnames or []):
                raise ValueError('Exclusions CSV needs image,label_line,reason')
            for item in reader:
                key = ((ep.parent/item['image']).resolve(), int(item['label_line']))
                if key not in valid or key in exclusions or not item['reason'].strip():
                    raise ValueError('Invalid or duplicate head exclusion')
                exclusions[key] = item['reason'].strip()
    output.mkdir(parents=True, exist_ok=True)
    records, crops, skipped = [], [], []
    seen_ids = set()
    for split in SPLITS:
        for sub in ('helmet', 'no_helmet'):
            (output/'head_cls'/split/sub).mkdir(parents=True, exist_ok=True)
        (output/'detection'/'images'/split).mkdir(parents=True, exist_ok=True)
        (output/'detection'/'labels'/split).mkdir(parents=True, exist_ok=True)
    fingerprint = hashlib.sha256()
    if head_exclusions:
        fingerprint.update(('head_exclusions='+sha256(Path(head_exclusions))+'\n').encode())
    for row in rows:
        fingerprint.update(f"{row['image_sha256']}:{row['label_sha256']}:{row['split']}:{row['group_id']}\n".encode())
        uid = hashlib.sha256(f"{row['group_id']}:{row['image_sha256']}".encode()).hexdigest()[:20]
        image_rel = Path('detection/images')/row['split']/(uid+row['image'].suffix.lower())
        label_rel = Path('detection/labels')/row['split']/(uid+'.txt')
        # Copy for a portable, immutable prepared set; no external symlinks.
        shutil.copy2(row['image'], output/image_rel)
        shutil.copy2(row['label'], output/label_rel)
        record = {'id': uid, 'image': image_rel.as_posix(), 'label': label_rel.as_posix(),
                  'group_id': row['group_id'], 'split': row['split'], 'boxes': row['boxes'],
                  'source_image': str(row['image']), 'image_sha256': row['image_sha256']}
        if uid in seen_ids:
            raise ValueError(f'Ảnh trùng trong cùng group: {row["image"]}. Bỏ bản trùng rồi chạy lại vào thư mục mới.')
        seen_ids.add(uid)
        records.append(record)
        with Image.open(row['image']) as image:
            image = image.convert('RGB')
            for box in row['boxes']:
                if box['class_id'] == 0:
                    continue
                coords = crop_box(box['bbox'], *image.size, ratio)
                base = {'source_id': uid, 'group_id': row['group_id'], 'split': row['split'],
                        'label_line': box['line'], 'x1': coords[0], 'y1': coords[1], 'x2': coords[2], 'y2': coords[3]}
                if (row['image'], box['line']) in exclusions:
                    skipped.append({**base, 'reason': exclusions[(row['image'], box['line'])]})
                    continue
                if coords[2]-coords[0] < min_size or coords[3]-coords[1] < min_size:
                    skipped.append({**base, 'reason': 'crop_too_small'})
                    continue
                name = 'helmet' if box['class_id'] in (1, 3) else 'no_helmet'
                rel = Path('head_cls')/row['split']/name/f'{uid}_{box["line"]:04d}.jpg'
                image.crop(coords).save(output/rel, quality=95)
                crops.append({**base, 'class_name': name, 'crop': rel.as_posix(), 'crop_sha256': sha256(output/rel)})
    fingerprint.update(f'crop_ratio={ratio};min_size={min_size}'.encode())
    summary = {s: {'images': sum(r['split']==s for r in records),
                   'groups': len({r['group_id'] for r in records if r['split']==s}),
                   'detection_classes': dict(Counter(NAMES[b['class_id']] for r in records if r['split']==s for b in r['boxes'])),
                   'head_classes': dict(Counter(c['class_name'] for c in crops if c['split']==s))} for s in SPLITS}
    info = {'schema_version': 1, 'names': NAMES, 'fingerprint': fingerprint.hexdigest(),
            'crop_ratio': ratio, 'min_size': min_size, 'records': records, 'summary': summary,
            'skipped_crops': len(skipped), 'manual_head_exclusions': len(exclusions), 'leakage_checks': 'group ID, file hash, decoded pixel hash',
            'limitations': 'Checks cannot detect near-duplicate frames if group IDs are wrong.'}
    write_json(output/'dataset.json', info)
    write_json(output/'skipped_crops.json', skipped)
    fields = ['source_id', 'group_id', 'split', 'label_line', 'x1', 'y1', 'x2', 'y2', 'class_name', 'crop', 'crop_sha256']
    write_csv(output/'crops.csv', crops, fields)
    for split in SPLITS:
        contact_sheet(output, crops, split)
    (output/'detection/data.yaml').write_text(yaml.safe_dump({'path': '.', **{s:f'images/{s}' for s in SPLITS}, 'names': dict(enumerate(NAMES))}, sort_keys=False), encoding='utf-8')
    print(summary)
    print(f'Đã chuẩn bị {len(crops)} crop; bỏ {len(skipped)} crop nhỏ/không rõ. Xem preview_*.jpg trước khi train.')
    return info


def main():
    parser = argparse.ArgumentParser(description='TV2: lập manifest, chống rò rỉ, cắt vùng đầu từ nhãn thật.')
    sub = parser.add_subparsers(dest='command', required=True)
    init = sub.add_parser('manifest')
    init.add_argument('--data', required=True, type=Path)
    init.add_argument('--output', default='data/manifest.csv', type=Path)
    init.add_argument('--group-regex', help='Nhóm bắt đầu tiên là video/sequence ID; bỏ trống để điền CSV thủ công.')
    prep = sub.add_parser('prepare')
    prep.add_argument('--manifest', default='data/manifest.csv', type=Path)
    prep.add_argument('--output', default='data/tv2_prepared', type=Path)
    prep.add_argument('--crop-ratio', type=float, default=.42)
    prep.add_argument('--min-size', type=int, default=12)
    prep.add_argument('--head-exclusions', type=Path)
    args = parser.parse_args()
    if args.command == 'manifest':
        make_manifest(args.data, args.output, args.group_regex)
    else:
        prepare(args.manifest, args.output, args.crop_ratio, args.min_size, args.head_exclusions)


if __name__ == '__main__':
    main()
