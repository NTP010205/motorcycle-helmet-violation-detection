from __future__ import annotations

import argparse
import math
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from .common import NAMES, normalized_names, read_json, sha256, write_csv, write_json
from .metrics import evaluate_map50, flatten_analysis


def raw_items(detections):
    return [{'class_id': NAMES.index(d['label']), 'conf': d['conf'],
             'bbox': [d['x1'], d['y1'], d['x2'], d['y2']]} for d in detections]


def main(argv=None):
    import cv2
    import torch
    from ultralytics import YOLO
    from src.detector.detect import HelmetDetector
    from src.association import associate_detections, load_config
    from src.head_cls import HeadClassifier
    parser = argparse.ArgumentParser(description='Đối sánh baseline/TV1/TV1+TV3/TV1+TV3+TV2 bằng cùng AP50.')
    parser.add_argument('--data', type=Path, default=Path('data/tv2_prepared'))
    parser.add_argument('--baseline', type=Path, default=Path('runs/tv2/baseline/weights/best.pt'))
    parser.add_argument('--head', type=Path, default=Path('runs/tv2/head/best.pt'))
    parser.add_argument('--detector', type=Path, default=Path('weights/det_v1_experimental_v20.pt'))
    parser.add_argument('--split', choices=['val', 'test'], default='test')
    parser.add_argument('--output', type=Path, default=Path('runs/tv2/comparison'))
    parser.add_argument('--device', default='cpu', help='cpu hoặc 0; cùng thiết bị cho các mô hình.')
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--conf', type=float, default=.001, help='Ngưỡng thu thập thấp để tính AP.')
    parser.add_argument('--operating-conf', type=float, default=.25)
    parser.add_argument('--limit', type=int, default=0, help='0: toàn tập. >0: chỉ kiểm thử một phần, báo rõ trong kết quả.')
    args = parser.parse_args(argv)
    if not 0 <= args.conf <= args.operating_conf <= 1 or args.imgsz < 32 or args.limit < 0:
        parser.error('0 <= conf <= operating-conf <= 1; imgsz >= 32; limit >= 0.')
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('Output đã có dữ liệu; chọn output mới.')
    for path in (args.baseline, args.head, args.detector):
        if not path.is_file():
            raise FileNotFoundError(path)
    info = read_json(args.data/'dataset.json')
    records = [r for r in info['records'] if r['split'] == args.split]
    full_count = len(records)
    records = records[:args.limit] if args.limit else records
    if not records:
        parser.error('Tập đánh giá rỗng.')
    baseline = YOLO(str(args.baseline))
    normalized_names(baseline.names)
    detector = HelmetDetector(args.detector, imgsz=args.imgsz, device=args.device)
    head = HeadClassifier(args.head, args.device)
    if head.metadata['dataset_fingerprint'] != info['fingerprint']:
        parser.error('Checkpoint head và bộ dữ liệu không khớp.')
    config = replace(load_config(), head_crop_height_ratio=head.crop_ratio)
    experiment = args.baseline.parent.parent/'tv2_experiment.json'
    if not experiment.is_file() or read_json(experiment)['dataset_fingerprint'] != info['fingerprint']:
        parser.error('Cần baseline được train bằng train_baseline trên cùng dataset (tv2_experiment.json).')

    detector_experiment_path = args.detector.parent.parent/'tv2_experiment.json'
    verified_split = False
    if detector_experiment_path.is_file():
        if read_json(detector_experiment_path).get('dataset_fingerprint') != info['fingerprint']:
            parser.error('TV1 detector uses a different dataset fingerprint.')
        verified_split = True
    training_note = ('Both detector training records match this dataset split; inspect epochs, batch and seed for other differences.'
                     if verified_split else 'Original TV1 training images are unavailable; test overlap is unknown. This is an as-delivered comparison.')

    def sync():
        if torch.cuda.is_available() and args.device != 'cpu':
            torch.cuda.synchronize()

    def timed(call):
        sync()
        start = time.perf_counter()
        result = call()
        sync()
        return result, time.perf_counter()-start

    discarded = {'baseline_yolov8n': 0, 'tv1': 0}

    def predict_baseline(frame):
        result = baseline.predict(frame, conf=args.conf, imgsz=args.imgsz, device=args.device, verbose=False)[0]
        from src.detector.geometry import prediction_items
        rows, skipped = prediction_items(result, frame.shape[1], frame.shape[0], range(5))
        discarded['baseline_yolov8n'] += skipped
        return rows

    first = cv2.imread(str(args.data/records[0]['image']))
    if first is None:
        raise ValueError('Không đọc được ảnh warmup.')
    predict_baseline(first)
    warm = detector.detect(first, conf=args.conf)
    head(np.zeros((64, 64, 3), dtype=np.uint8))
    associate_detections(warm, frame=first, config=config, head_classifier=head)
    discarded = {'baseline_yolov8n': 0, 'tv1': 0}
    methods = ('baseline_yolov8n', 'tv1_raw', 'tv1_tv3', 'tv1_tv3_tv2_review')
    predictions = {m: {} for m in methods}
    timings = {m: [] for m in methods}
    evidence = []
    for index, record in enumerate(records):
        frame = cv2.imread(str(args.data/record['image']))
        if frame is None:
            raise ValueError(f'Không đọc được {record["image"]}')
        base, base_time = timed(lambda: predict_baseline(frame))
        raw, det_time = timed(lambda: detector.detect(frame, conf=args.conf))
        discarded['tv1'] += getattr(detector, 'last_discarded_boxes', 0)
        linked, assoc_time = timed(lambda: associate_detections(raw, frame=frame, config=config))
        checked, head_time = timed(lambda: associate_detections(raw, frame=frame, config=config, head_classifier=head))
        checks = [r['head_check'] for b in checked['bikes'] for r in b['riders']]
        if any(c['status'] != 'ok' for c in checks):
            raise RuntimeError('Phân loại vùng đầu bị lỗi; không xuất báo cáo như thể TV2 đã chạy thành công.')
        for method, items, elapsed in zip(methods,
                (base, raw_items(raw), flatten_analysis(linked), flatten_analysis(checked)),
                (base_time, det_time, det_time+assoc_time, det_time+head_time)):
            predictions[method][record['id']] = items
            timings[method].append(elapsed)
        evidence.append({'image_id': record['id'],
                         'bikes': len(checked['bikes']), 'head_calls': len(checks),
                         'review_before': sum(b['needs_review'] for b in linked['bikes']),
                         'review_after': sum(b['needs_review'] for b in checked['bikes']),
                         'head_disagreement_bikes': sum('head_model_disagreement' in b['review_reasons'] for b in checked['bikes']),
                         'unassigned_riders': len(checked['unassigned_riders'])})
        print(f'{index+1}/{len(records)}', end='\r', flush=True)
    results, table = {}, []
    for method in methods:
        metrics = evaluate_map50(records, predictions[method], args.operating_conf)
        times = timings[method]
        metrics.update({'mean_ms': 1000*float(np.mean(times)), 'p95_ms': 1000*float(np.percentile(times, 95)),
                        'fps': len(times)/sum(times)})
        results[method] = metrics
        table.append({'method': method, 'mAP50_101': metrics['mAP50_101'],
                      'supported_classes': metrics['evaluated_classes'], 'images': len(records),
                      'mean_ms': metrics['mean_ms'], 'p95_ms': metrics['p95_ms'], 'fps': metrics['fps']})
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output/'metrics.json', {'split': args.split, 'full_split_images': full_count,
               'evaluated_images': len(records), 'partial_run': len(records) != full_count,
               'dataset_fingerprint': info['fingerprint'], 'device': args.device, 'imgsz': args.imgsz, 'detector_training_verified_same_split': verified_split,
               'collection_conf': args.conf, 'discarded_zero_area_boxes': discarded, 'association_config': str(config),
               'weights_sha256': {name: sha256(path) for name, path in [('baseline', args.baseline), ('head', args.head), ('detector', args.detector)]},
               'methods': results, 'person_recovery_used': False,
               'limitations': [training_note, 'If using the bundled pilot: labels are assistant drafts and test has only 8 images; metrics are preliminary.',
                              'TV2 review mode flags disagreements without changing YOLO labels/confidences; detection AP may be identical to TV1+TV3.',
                              'Timing excludes disk IO and rendering; includes synchronized model inference and association after warmup.',
                              'Review counts use collection_conf; choose demo threshold separately on validation.']})
    write_csv(args.output/'comparison.csv', table)
    write_csv(args.output/'review_evidence.csv', evidence)
    write_json(args.output/'predictions.json', predictions)
    lines = ['# So sánh trên '+args.split, '', '| Phương pháp | mAP50 (101 điểm) | Lớp có GT | FPS |', '|---|---:|---:|---:|']
    for row in table:
        value = f"{row['mAP50_101']:.4f}" if row['mAP50_101'] is not None else 'N/A'
        lines.append(f"| {row['method']} | {value} | {row['supported_classes']}/5 | {row['fps']:.2f} |")
    lines += ['', f'Zero-area predictions discarded: {discarded}. COCO person recovery is not included in this five-class AP table.', 'TV2 hiện kiểm tra chéo và gắn cờ REVIEW, không tự thay nhãn. AP của hai hàng pipeline có thể bằng nhau.',
              training_note, 'Bộ pilot đi kèm chỉ có 8 ảnh test, nhãn sơ bộ; kết quả chưa đại diện thực tế.',
              f"Số ảnh: {len(records)}/{full_count}. Các lớp không có ground truth có AP=N/A và không nằm trong mẫu số mAP."]
    (args.output/'comparison.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print(f'\nĐã lưu bảng so sánh tại {args.output}')


if __name__ == '__main__':
    main()
