from __future__ import annotations

from pathlib import Path

from .common import HEAD_CLASSES

MEAN = [.485, .456, .406]
STD = [.229, .224, .225]


def build_model(pretrained=True):
    from torch import nn
    from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small
    model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT if pretrained else None)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, 2)
    return model


def transform(size=224, augment=False, profile="legacy"):
    from torchvision import transforms as T
    operations = [T.Resize((size, size), antialias=True)]
    if augment:
        operations += [T.RandomHorizontalFlip(), T.ColorJitter(brightness=.15, contrast=.15, saturation=.1)]
    if augment and profile == 'finetune_v4':
        operations += [T.RandomAffine(degrees=5, translate=(.025, .025), scale=(.95, 1.05)),
                       T.RandomApply([T.GaussianBlur(3, sigma=(.1, .8))], p=.15)]
    return T.Compose(operations + [T.ToTensor(), T.Normalize(MEAN, STD)])


def device_from_name(name='auto'):
    import torch
    if name == 'auto':
        return torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    if name.isdigit():
        name = f'cuda:{name}'
    device = torch.device(name)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA chưa sẵn sàng. Chọn --device cpu hoặc bật GPU trên Colab.')
    return device


def load_checkpoint(path, device='cpu'):
    import torch
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'Chưa có trọng số TV2: {path}. Chạy train_head trước.')
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if checkpoint.get('architecture') != 'mobilenet_v3_small' or checkpoint.get('class_to_idx') != HEAD_CLASSES:
        raise ValueError('Checkpoint không đúng kiến trúc/mapping TV2.')
    if checkpoint.get('normalize') != {'mean': MEAN, 'std': STD}:
        raise ValueError('Checkpoint dùng chuẩn hóa ảnh khác.')
    threshold = checkpoint.get('threshold', .5)
    ratio = checkpoint.get('crop_ratio', .42)
    if not 0 < threshold < 1 or not 0 < ratio <= 1:
        raise ValueError('Threshold/crop ratio của checkpoint không hợp lệ.')
    model = build_model(pretrained=False)
    model.load_state_dict(checkpoint['model_state'])
    model.to(device).eval()
    return model, checkpoint


def save_checkpoint(path, checkpoint):
    import os
    import torch
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    torch.save(checkpoint, temp)
    os.replace(temp, path)
