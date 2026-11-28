import importlib
import json
import sys
from pathlib import Path


def main():
    report = {'python': sys.version.split()[0], 'project_root': str(Path.cwd()), 'packages': {}, 'gpu': None}
    ok = True
    for name in ['torch', 'torchvision', 'ultralytics', 'cv2', 'numpy', 'PIL', 'yaml']:
        try:
            module = importlib.import_module(name)
            report['packages'][name] = getattr(module, '__version__', 'installed')
        except Exception as exc:
            report['packages'][name] = f'ERROR: {exc}'
            ok = False
    if not Path('src/pipeline.py').is_file():
        report['root_error'] = 'Mở terminal tại thư mục chứa src/, weights/ và requirements-tv2.txt.'
        ok = False
    try:
        import torch
        report['gpu'] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only'
    except ImportError:
        pass
    report['tv1_weights_present'] = Path('weights/det_v1_experimental_v20.pt').is_file()
    report['dataset_prepared'] = Path('data/tv2_prepared/dataset.json').is_file()
    report['tv2_weights_present'] = Path('runs/tv2/head/best.pt').is_file()
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
