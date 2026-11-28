from __future__ import annotations

import argparse
from pathlib import Path

from .common import NAMES, read_json, resolved_yolo_yaml, write_json


def main(argv=None):
    from ultralytics import YOLO
    parser = argparse.ArgumentParser(description='Baseline YOLOv8n, 5 lớp, dùng split của nhóm.')
    parser.add_argument('--data', type=Path, default=Path('data/tv2_prepared'))
    parser.add_argument('--output', type=Path, default=Path('runs/tv2/baseline'))
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--device', default=None, help='0 cho GPU, cpu cho CPU; bỏ trống để tự chọn.')
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--scratch', action='store_true', help='Chỉ kiểm thử hoặc chủ đích train từ đầu, không tải pretrained.')
    parser.add_argument('--no-plots', action='store_true')
    parser.add_argument('--profile', choices=['legacy', 'finetune_v4'], default='legacy')
    parser.add_argument('--model', choices=['yolov8n', 'yolov8m'], default='yolov8n')
    args = parser.parse_args(argv)
    if args.epochs < 1 or args.batch < 1 or args.imgsz < 32 or args.workers < 0:
        parser.error('Tham số train không hợp lệ.')
    info = read_json(args.data/'dataset.json')
    if any(info['summary']['train']['detection_classes'].get(n, 0) == 0 for n in NAMES):
        parser.error('Train baseline cần ít nhất một hộp thật cho mỗi lớp trong 5 lớp.')
    output = args.output.resolve()
    if args.resume:
        if args.resume.resolve() != output/'weights/last.pt':
            parser.error('Resume phải là --output/weights/last.pt.')
        saved = read_json(output/'tv2_experiment.json')
        if saved['dataset_fingerprint'] != info['fingerprint']:
            parser.error('Không resume với bộ dữ liệu khác.')
        if not saved['model'].startswith(args.model+'.'):
            parser.error('Resume must keep the same --model.')
        YOLO(str(args.resume)).train(resume=True, device=args.device, workers=args.workers)
    else:
        if output.exists() and any(output.iterdir()):
            parser.error('Output đã có dữ liệu. Dùng --resume hoặc output mới.')
        output.mkdir(parents=True, exist_ok=True)
        dataset = resolved_yolo_yaml(args.data, output/'data.resolved.yaml')
        initial = args.model+('.yaml' if args.scratch else '.pt')
        write_json(output/'tv2_experiment.json', {'dataset_fingerprint': info['fingerprint'],
                   'model': initial, 'pretrained': not args.scratch, 'epochs': args.epochs, 'imgsz': args.imgsz, 'batch': args.batch,
                   'seed': args.seed, 'names': NAMES, 'profile': args.profile, 'test_used_during_training': False})
        options = {} if args.profile == 'legacy' else dict(cos_lr=True, close_mosaic=min(10, args.epochs),
                       degrees=5., translate=.1, scale=.3, fliplr=.5, flipud=0., mosaic=.5, mixup=0.)
        YOLO(initial).train(data=str(dataset), epochs=args.epochs, batch=args.batch, imgsz=args.imgsz,
                               device=args.device, workers=args.workers, seed=args.seed, deterministic=True,
                               project=str(output.parent), name=output.name, exist_ok=True,
                               save=True, save_period=1, patience=12, val=True,
                               pretrained=not args.scratch, plots=not args.no_plots, **options)
    print(f'{args.model}: {output / "weights/best.pt"}. Chạy compare riêng trên test.')


if __name__ == '__main__':
    main()
