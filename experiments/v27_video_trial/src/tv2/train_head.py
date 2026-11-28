from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np

from .common import HEAD_CLASSES, classification_metrics, read_json, write_csv, write_json
from .model import MEAN, STD, build_model, device_from_name, load_checkpoint, save_checkpoint, transform


def seed_everything(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def seed_worker(worker_id):
    import torch
    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)


def main(argv=None):
    import torch
    from torch import nn
    from torch.utils.data import DataLoader
    from torchvision.datasets import ImageFolder
    parser = argparse.ArgumentParser(description='Huấn luyện MobileNetV3 Small trên crop nhãn thật.')
    parser.add_argument('--data', type=Path, default=Path('data/tv2_prepared'))
    parser.add_argument('--output', type=Path, default=Path('runs/tv2/head'))
    parser.add_argument('--epochs', type=int, default=30, help='Tổng epoch, kể cả khi resume.')
    parser.add_argument('--batch', type=int, default=32)
    parser.add_argument('--lr', type=float, default=.0003)
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--patience', type=int, default=8)
    parser.add_argument('--image-size', type=int, default=224)
    parser.add_argument('--resume', type=Path, help='last.pt; phải dùng cùng thư mục output và dữ liệu.')
    parser.add_argument('--profile', choices=['legacy', 'finetune_v4'], default='legacy')
    parser.add_argument('--scratch', action='store_true', help='Không tải ImageNet; chỉ dùng khi kiểm thử hoặc chủ đích train từ đầu.')
    args = parser.parse_args(argv)
    if min(args.epochs, args.batch, args.patience) < 1 or args.lr <= 0 or args.workers < 0 or args.image_size < 32:
        parser.error('epochs/batch/patience/lr > 0; workers >= 0; image-size >= 32.')
    if args.batch < 2:
        parser.error('MobileNet BatchNorm cần batch >= 2.')
    if args.scratch and args.profile != 'legacy':
        parser.error('finetune_v4 requires ImageNet initialization.')
    info = read_json(args.data/'dataset.json')
    for split in ('train', 'val'):
        if any(info['summary'][split]['head_classes'].get(name, 0) < 1 for name in HEAD_CLASSES):
            parser.error(f'{split} phải có cả helmet và no_helmet.')
    seed_everything(args.seed)
    device = device_from_name(args.device)
    train = ImageFolder(args.data/'head_cls/train', transform(args.image_size, True, profile=args.profile))
    val = ImageFolder(args.data/'head_cls/val', transform(args.image_size))
    if train.class_to_idx != HEAD_CLASSES or val.class_to_idx != HEAD_CLASSES:
        raise ValueError('Tên thư mục phân loại không đúng helmet/no_helmet.')
    if len(train) < 2:
        raise ValueError('Cần ít nhất 2 crop train.')
    output = args.output.resolve()
    history, best, bad, start = [], -1., 0, 0
    signature = {'image_size': args.image_size, 'batch': args.batch, 'seed': args.seed, 'lr': args.lr,
                 'dataset_fingerprint': info['fingerprint'], 'crop_ratio': info['crop_ratio']}
    if args.profile != 'legacy':
        signature['profile'] = args.profile
        signature['schedule_epochs'] = args.epochs
    if args.resume:
        if args.resume.resolve().parent != output or args.resume.name != 'last.pt':
            parser.error('--resume phải trỏ last.pt trong cùng --output.')
        model, previous = load_checkpoint(args.resume, device)
        if previous.get('training_signature') != signature:
            parser.error('Resume cần cùng dữ liệu, crop, batch, lr, seed và image-size.')
        history = previous['history']
        best, bad, start = previous['best_macro_f1'], previous['bad_epochs'], previous['epoch']+1
        if not (output/'best.pt').is_file():
            parser.error('Thiếu best.pt của lần train trước. Khôi phục cùng last.pt.')
    else:
        if output.exists() and any(output.iterdir()):
            parser.error('Output đã có dữ liệu: dùng --resume hoặc chọn --output mới.')
        model = build_model(pretrained=not args.scratch).to(device)
    if start >= args.epochs:
        parser.error('Checkpoint đã đạt tổng --epochs. Tăng --epochs để tiếp tục.')
    output.mkdir(parents=True, exist_ok=True)
    counts = np.bincount(train.targets, minlength=2)
    weights = torch.tensor(len(train)/(2*counts), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    if args.profile == 'finetune_v4':
        optimizer = torch.optim.AdamW([{'params': model.features.parameters(), 'lr': args.lr*.1},
                                       {'params': model.classifier.parameters(), 'lr': args.lr}], weight_decay=.0001)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.0001)
    if args.resume:
        optimizer.load_state_dict(previous['optimizer_state'])
    write_json(output/'training_config.json', {**vars(args), 'data': str(args.data.resolve()),
              'output': str(output), 'resume': str(args.resume) if args.resume else None,
              'device': str(device), 'training_signature': signature,
              'pretrained_imagenet': previous['pretrained_imagenet'] if args.resume else not args.scratch,
              'torch_version': str(torch.__version__), 'class_counts': counts.tolist()})
    for epoch in range(start, args.epochs):
        seed_everything(args.seed+epoch)
        generator = torch.Generator().manual_seed(args.seed+epoch)
        loader = DataLoader(train, batch_size=min(args.batch, len(train)), shuffle=True,
                            num_workers=args.workers, worker_init_fn=seed_worker, generator=generator,
                            drop_last=len(train) % min(args.batch, len(train)) == 1)
        model.train()
        if args.profile == 'finetune_v4':
            # Warm up the new head, then fine tune the backbone at 1/10 learning rate.
            warmup = min(3, max(0, args.epochs-1))
            for parameter in model.features.parameters():
                parameter.requires_grad_(epoch >= warmup)
            # Small batches should not overwrite pretrained BatchNorm statistics.
            for module in model.modules():
                if isinstance(module, nn.modules.batchnorm._BatchNorm):
                    module.eval()
            import math
            factor = .1 + .9*(1+math.cos(math.pi*epoch/max(1, args.epochs-1)))/2
            optimizer.param_groups[0]['lr'] = args.lr*.1*factor
            optimizer.param_groups[1]['lr'] = args.lr*factor
        total_loss, seen = 0., 0
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(inputs), targets)
            if not torch.isfinite(loss).item():
                raise RuntimeError('Loss NaN/Inf; dừng để không ghi đè checkpoint tốt.')
            loss.backward()
            if args.profile == 'finetune_v4':
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            total_loss += float(loss.item())*len(targets)
            seen += len(targets)
        model.eval()
        true, pred = [], []
        with torch.inference_mode():
            for inputs, targets in DataLoader(val, batch_size=args.batch, num_workers=args.workers):
                logits = model(inputs.to(device))
                if not torch.isfinite(logits).all().item():
                    raise RuntimeError('Validation logits NaN/Inf.')
                predictions = logits.argmax(1).cpu().tolist()
                true += targets.tolist()
                pred += predictions
        metrics = classification_metrics(true, pred)
        improved = metrics['macro_f1'] > best
        best, bad = (metrics['macro_f1'], 0) if improved else (best, bad+1)
        row = {'epoch': epoch+1, 'train_loss': total_loss/seen,
               'learning_rate': optimizer.param_groups[-1]['lr'],
               'val_accuracy': metrics['accuracy'], 'val_macro_f1': metrics['macro_f1']}
        history.append(row)
        checkpoint = {'schema_version': 1, 'architecture': 'mobilenet_v3_small',
                      'class_to_idx': HEAD_CLASSES, 'image_size': args.image_size,
                      'normalize': {'mean': MEAN, 'std': STD}, 'threshold': .5,
                      'crop_ratio': info['crop_ratio'], 'dataset_fingerprint': info['fingerprint'],
                      'training_signature': signature, 'pretrained_imagenet': previous['pretrained_imagenet'] if args.resume else not args.scratch,
                      'model_state': model.state_dict(), 'optimizer_state': optimizer.state_dict(),
                      'epoch': epoch, 'best_macro_f1': best, 'bad_epochs': bad, 'history': history}
        if improved:
            save_checkpoint(output/'best.pt', checkpoint)
        save_checkpoint(output/'last.pt', checkpoint)
        write_csv(output/'history.csv', history)
        write_json(output/'last_val_metrics.json', metrics)
        print(row, flush=True)
        if bad >= args.patience and (args.profile == 'legacy' or epoch >= 3):
            print('Dừng sớm theo macro F1 validation.')
            break
    print(f'Đã lưu {output / "best.pt"}; chưa đánh giá test. Chạy evaluate_head riêng.')


if __name__ == '__main__':
    main()
