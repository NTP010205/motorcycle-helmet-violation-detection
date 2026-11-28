from __future__ import annotations

import argparse
import csv
from pathlib import Path

from PIL import Image, ImageDraw

from .common import HEAD_CLASSES, classification_metrics, read_json, sha256, write_csv, write_json
from .model import device_from_name, load_checkpoint, save_checkpoint, transform


def best_threshold(targets, probabilities):
    candidates = [i/100 for i in range(5, 96)]
    scores = [(classification_metrics(targets, [int(p >= t) for p in probabilities])['macro_f1'],
               -abs(t-.5), t) for t in candidates]
    return max(scores)[2]


def draw_confusion(metrics, path):
    canvas = Image.new('RGB', (640, 400), 'white')
    draw = ImageDraw.Draw(canvas)
    draw.text((25, 15), 'Confusion matrix (rows: true / columns: predicted)', fill='black')
    names = list(HEAD_CLASSES)
    for j, name in enumerate(names):
        draw.text((220+j*190, 60), name, fill='black')
    max_value = max(1, max(max(row) for row in metrics['confusion_matrix']))
    for i, name in enumerate(names):
        draw.text((20, 145+i*125), name, fill='black')
        for j in range(2):
            count = metrics['confusion_matrix'][i][j]
            shade = int(240-140*count/max_value)
            rect = (170+j*190, 100+i*125, 350+j*190, 215+i*125)
            draw.rectangle(rect, fill=(shade, min(255, shade+15), 250))
            draw.text((250+j*190, 145+i*125), str(count), fill='black')
    canvas.save(path)


def main(argv=None):
    import torch
    from torch.utils.data import Dataset, DataLoader
    parser = argparse.ArgumentParser(description='Đánh giá phân loại đầu trên val/test và xuất lỗi.')
    parser.add_argument('--data', type=Path, default=Path('data/tv2_prepared'))
    parser.add_argument('--weights', type=Path, default=Path('runs/tv2/head/best.pt'))
    parser.add_argument('--split', choices=['val', 'test'], default='test')
    parser.add_argument('--output', type=Path, default=Path('runs/tv2/head_test'))
    parser.add_argument('--device', default='auto')
    parser.add_argument('--batch', type=int, default=32)
    parser.add_argument('--tune-threshold', action='store_true')
    args = parser.parse_args(argv)
    if args.tune_threshold and args.split != 'val':
        parser.error('Chỉ chọn threshold trên validation; tuyệt đối không tune trên test.')
    if args.batch < 1:
        parser.error('--batch >= 1')
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('Output đã có dữ liệu. Chọn --output mới để tránh ghi đè báo cáo.')
    info = read_json(args.data/'dataset.json')
    device = device_from_name(args.device)
    model, checkpoint = load_checkpoint(args.weights, device)
    if checkpoint['dataset_fingerprint'] != info['fingerprint']:
        parser.error('Dataset không trùng bản dùng để train. Chuẩn bị thí nghiệm mới có nguồn gốc rõ ràng.')
    with (args.data/'crops.csv').open(encoding='utf-8-sig', newline='') as f:
        rows = [r for r in csv.DictReader(f) if r['split'] == args.split]
    if not rows:
        parser.error(f'Không có crop trong {args.split}.')
    preprocessing = transform(checkpoint['image_size'])

    class Crops(Dataset):
        def __len__(self):
            return len(rows)

        def __getitem__(self, index):
            with Image.open(args.data/rows[index]['crop']) as im:
                return preprocessing(im.convert('RGB'))

    probabilities = []
    with torch.inference_mode():
        for batch in DataLoader(Crops(), batch_size=args.batch):
            logits = model(batch.to(device))
            if not torch.isfinite(logits).all().item():
                raise RuntimeError('Model trả NaN/Inf; không xuất metrics không hợp lệ.')
            probabilities += logits.softmax(1)[:, 1].cpu().tolist()
    targets = [HEAD_CLASSES[r['class_name']] for r in rows]
    threshold = float(checkpoint.get('threshold', .5))
    if args.tune_threshold:
        if set(targets) != {0, 1}:
            parser.error('Validation cần cả 2 lớp để chọn threshold.')
        threshold = best_threshold(targets, probabilities)
    predictions = [int(p >= threshold) for p in probabilities]
    metrics = classification_metrics(targets, predictions)
    metrics.update({'split': args.split, 'threshold': threshold, 'weights_sha256': sha256(args.weights),
                    'dataset_fingerprint': info['fingerprint'], 'threshold_selected_on_this_split': args.tune_threshold})
    args.output.mkdir(parents=True, exist_ok=True)
    if args.tune_threshold:
        checkpoint['threshold'] = threshold
        checkpoint['threshold_selection'] = {'split': 'val', 'grid': '.05:.01:.95', 'criterion': 'macro_f1',
                                             'dataset_fingerprint': info['fingerprint']}
        checkpoint.pop('optimizer_state', None)
        save_checkpoint(args.output/'best_calibrated.pt', checkpoint)
    exported = [{**row, 'predicted': list(HEAD_CLASSES)[pred], 'p_no_helmet': prob,
                 'correct': int(target == pred)}
                for row, target, pred, prob in zip(rows, targets, predictions, probabilities)]
    write_json(args.output/'metrics.json', metrics)
    write_csv(args.output/'predictions.csv', exported)
    write_csv(args.output/'errors.csv', [r for r in exported if not r['correct']], list(exported[0]))
    draw_confusion(metrics, args.output/'confusion_matrix.png')
    print(metrics)


if __name__ == '__main__':
    main()
