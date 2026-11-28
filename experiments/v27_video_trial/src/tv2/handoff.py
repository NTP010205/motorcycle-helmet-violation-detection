"""Build a portable integration bundle from a successfully completed, real run."""
import argparse
import json
from pathlib import Path
import shutil
import tempfile
import zipfile
from src.tv2.common import read_json, sha256, write_json


def pack(run, output):
    run, output = Path(run).resolve(), Path(output).resolve()
    state = read_json(run/'autorun_state.json')
    if state.get('status') != 'COMPLETE':
        raise ValueError('Run is not COMPLETE; do not hand off an unfinished model as final.')
    files = {
        'weights/tv1_best.pt': Path(state['models']['tv1_yolov8m'])/'weights/best.pt',
        'weights/baseline_best.pt': Path(state['models']['baseline_yolov8n'])/'weights/best.pt',
        'weights/head_best_calibrated.pt': Path(state['head_val'])/'best_calibrated.pt',
        'dataset_used.json': run/'dataset_used.json',
        'annotations_used.json': run/'annotations_used.json',
        'autorun_state.json': run/'autorun_state.json',
    }
    for name, path in files.items():
        if not path.is_file():
            raise FileNotFoundError(f'Missing required handoff artifact {name}: {path}')
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)/'BAN_GIAO_TV123';root.mkdir()
        for name, source in files.items():
            (root/name).parent.mkdir(parents=True, exist_ok=True);shutil.copy2(source,root/name)
        shutil.copytree(run/'code_used',root/'code')
        # Include reviewed data for reproducibility, including exact train/val/test membership.
        shutil.copytree(Path(state['dataset_path']),root/'dataset',ignore=shutil.ignore_patterns('__pycache__'))
        for name in ['head_val','head_test','comparison']:
            shutil.copytree(Path(state[name]),root/'reports'/name,ignore=shutil.ignore_patterns('*.pt'))
        for name, folder in state['models'].items():
            dest=root/'training'/name;dest.mkdir(parents=True)
            for pattern in ['*.json','*.csv','*.yaml','*.png']:
                for path in Path(folder).glob(pattern):shutil.copy2(path,dest/path.name)
        for name in ['demo_coverage.csv','demo_coverage.json','data_audit_auto.json']:
            if (run/name).is_file():shutil.copy2(run/name,root/name)
        (root/'README.md').write_text('''# Bàn giao tích hợp TV1–TV2–TV3

Đây là kết quả thực tế của lần chạy được ghi trong autorun_state.json. COMPLETE chỉ xác nhận chạy xong, không chứng minh độ chính xác cao.

- TV1: weights/tv1_best.pt; code/src/detector; dataset và thông tin nguồn.
- TV2: weights/head_best_calibrated.pt, weights/baseline_best.pt; code/src/tv2; reports/head_test và reports/comparison.
- TV3: code/src/association và code/src/pipeline.py. Giữ REVIEW cho vai trò chưa xác định.
- TV4: dùng code/src/tv2/demo.py để tích hợp trước, sau đó nối giao diện.

Từ thư mục code, cài `python -m pip install -r requirements-tv2.txt`, rồi chạy:

```bash
python -m src.tv2.demo --input /duong/dan/anh.jpg --output ../demo.jpg --detector ../weights/tv1_best.pt --head ../weights/head_best_calibrated.pt --no-person-recovery --device cpu
```

Lệnh trên dùng detector TV1. Nếu muốn nhánh COCO hỗ trợ, thêm checkpoint COCO gốc và --person-model; phải báo rõ đây là nhánh hỗ trợ, vai trò chưa được xác minh.

Đường dẫn tuyệt đối trong autorun_state.json/metadata là dấu vết máy huấn luyện, cần thay khi chuyển máy. Dataset và weights trong ZIP dùng đường dẫn tương đối như lệnh trên. Không tải checkpoint từ người lạ.

Nhóm cần thêm: báo cáo theo mẫu môn học, video demo, bảng phân công và phân tích lỗi. Khi công bố/demo, làm mờ mặt và biển số theo kế hoạch nhóm. Bộ test pilot đã được xem trong quá trình sửa lỗi; không coi là đánh giá độc lập cuối cùng.
''',encoding='utf-8')
        write_json(root/'SHA256.json',{p.relative_to(root).as_posix():sha256(p) for p in root.rglob('*') if p.is_file()})
        temp=output.with_suffix('.tmp')
        with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED,allowZip64=True) as z:
            for p in root.rglob('*'):
                if p.is_file():z.write(p,p.relative_to(root.parent))
        temp.replace(output)
    print('Bàn giao:',output)
    return output


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();pack(a.run,a.output)
