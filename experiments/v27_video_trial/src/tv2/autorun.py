"""One command to restore data, resume missing training, evaluate, demo and package.

No generated annotations are accepted as ground truth. Existing training artifacts
are preserved and matched by dataset fingerprint. Five-class AP excludes recovery.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile

from src.tv2.common import NAMES, read_json, sha256, write_json

PROJECT = Path(__file__).resolve().parents[2]


def code_fingerprint():
    digest = hashlib.sha256()
    for path in sorted((PROJECT/'src').rglob('*.py')):
        digest.update(path.relative_to(PROJECT).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def choose_stage(parent, name, signature, required):
    """Reuse only a successful stage whose recorded output bytes still match."""
    key = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:16]
    base = Path(parent)/(name+'_'+key)
    for attempt in range(1000):
        folder = base if attempt == 0 else base.with_name(base.name+f'_retry_{attempt}')
        stamp = folder/'_SUCCESS.json'
        if stamp.is_file():
            record = read_json(stamp)
            if (record.get('signature') == signature and all((folder/p).is_file() for p in required)
                    and all((folder/p).is_file() and sha256(folder/p) == digest
                            for p, digest in record.get('outputs', {}).items()) and record.get('outputs')):
                return folder, True
        if not folder.exists():
            return folder, False
    raise RuntimeError('Too many incomplete stage attempts; inspect logs.')


def complete_stage(folder, signature, required):
    folder = Path(folder)
    if not all((folder/p).is_file() for p in required):
        raise RuntimeError(f'Stage did not create required outputs: {folder}')
    files = {p.relative_to(folder).as_posix(): sha256(p) for p in folder.rglob('*') if p.is_file() and p.name != '_SUCCESS.json'}
    write_json(folder/'_SUCCESS.json', {'signature': signature, 'outputs': files})


def run_command(log, *args):
    log = Path(log)
    log.parent.mkdir(parents=True, exist_ok=True)
    print('RUN:', ' '.join(map(str, args)), flush=True)
    with log.open('w', encoding='utf-8') as stream:
        process = subprocess.Popen([sys.executable, '-u', *map(str, args)], cwd=PROJECT,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                   encoding='utf-8', errors='replace')
        for line in process.stdout:
            print(line, end='', flush=True)
            stream.write(line)
            stream.flush()
        code = process.wait()
    if code:
        raise RuntimeError(f'Command failed ({code}); full error log: {log}')


def ensure_data(runs, prepared, annotation_path=None):
    from src.tv1_data.export import export, validate
    from src.tv1_data.audit import audit
    from src.tv2.data import prepare
    annotations = Path(annotation_path).resolve() if annotation_path else PROJECT/'data/helmet_pilot/annotations.json'
    if annotation_path:
        validate(annotations)
        token = sha256(annotations)[:16]
        exported = runs/'reviewed_data'/token/'export'
        prepared = runs/'reviewed_data'/token/'prepared'
        if not (exported/'manifest.csv').is_file():
            export(annotations, exported)
        if not (prepared/'dataset.json').is_file():
            prepare(exported/'manifest.csv', prepared, head_exclusions=exported/'head_exclusions.csv')
        report = audit(annotations, exported/'manifest.csv', prepared, exported/'head_exclusions.csv')
        write_json(runs/'data_audit_auto.json', report)
        return prepared, read_json(prepared/'dataset.json')
    if not annotations.is_file():
        raise FileNotFoundError('Missing annotation file. Use the complete new project ZIP; labels cannot be invented.')
    annotation_data = read_json(annotations)
    missing = [r for r in annotation_data['images'] if not (annotations.parent/r['image']).is_file()]
    if missing:
        from src.tv1_data.source import collect
        restore = runs/'restored_source'
        if not (restore/'annotations.json').is_file():
            collect(restore, PROJECT/'data/helmet_source', PROJECT/'data/helmet_pilot_recipe.json')
        restored = {r['id']: r for r in read_json(restore/'annotations.json')['images']}
        for item in missing:
            source = restore/restored[item['id']]['image']
            if sha256(source) != item['image_sha256']:
                raise ValueError('Restored image hash differs from the reviewed annotation; stopping.')
            destination = annotations.parent/item['image']
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
    validate(annotations)
    exported = PROJECT/'data/helmet_pilot_export'
    if not (prepared/'dataset.json').is_file() or not (exported/'manifest.csv').is_file():
        token = sha256(annotations)[:12]
        exported = runs/'restored_data'/token/'export'
        prepared = runs/'restored_data'/token/'prepared'
        if not (exported/'manifest.csv').is_file():
            if exported.exists() and any(exported.iterdir()):
                exported = exported.with_name('export_'+str(time.time_ns()))
            export(annotations, exported)
        if not (prepared/'dataset.json').is_file():
            if prepared.exists() and any(prepared.iterdir()):
                prepared = prepared.with_name('prepared_'+str(time.time_ns()))
            prepare(exported/'manifest.csv', prepared, head_exclusions=exported/'head_exclusions.csv')
    try:
        report = audit(annotations, exported/'manifest.csv', prepared, exported/'head_exclusions.csv')
    except (FileNotFoundError, ValueError, KeyError) as error:
        # Authoritative source annotations/images were already validated above.
        # Repair derived files in a NEW folder; never overwrite user corrections.
        print('Rebuilding incomplete/inconsistent derived data:', error, flush=True)
        repair = runs/'restored_data'/('repair_'+str(time.time_ns()))
        exported, prepared = repair/'export', repair/'prepared'
        export(annotations, exported)
        prepare(exported/'manifest.csv', prepared, head_exclusions=exported/'head_exclusions.csv')
        report = audit(annotations, exported/'manifest.csv', prepared, exported/'head_exclusions.csv')
    write_json(runs/'data_audit_auto.json', report)
    return prepared, read_json(prepared/'dataset.json')


def detector_plan(folder, fingerprint, model_name):
    best, last = folder/'weights/best.pt', folder/'weights/last.pt'
    if not best.is_file():
        return 'new', {}
    config = read_json(folder/'tv2_experiment.json')
    if config.get('dataset_fingerprint') != fingerprint or not config.get('model', '').startswith(model_name+'.'):
        raise ValueError(f'Existing {folder} uses another dataset/model. Use a new --run-name; no files were overwritten.')
    from ultralytics import YOLO
    from src.tv2.common import normalized_names
    model = YOLO(str(best))
    normalized_names(model.names)
    del model
    if last.is_file():
        model = YOLO(str(last))
        ckpt = model.ckpt
        epoch = ckpt.get('epoch', -1)
        unfinished = epoch >= 0 and epoch+1 < config['epochs'] and ckpt.get('optimizer') is not None
        del model
        if unfinished:
            return 'resume', config
    return 'reuse', config


def head_plan(folder, fingerprint):
    best, last = folder/'best.pt', folder/'last.pt'
    if not best.is_file():
        return 'new', {}
    import torch
    from src.tv2.model import load_checkpoint
    model, meta = load_checkpoint(best)
    del model
    if meta['dataset_fingerprint'] != fingerprint:
        raise ValueError('Existing head model uses another dataset. Choose a new --run-name.')
    config = read_json(folder/'training_config.json') if (folder/'training_config.json').is_file() else {}
    if last.is_file():
        saved = torch.load(last, map_location='cpu', weights_only=True)
        if saved['dataset_fingerprint'] != fingerprint:
            raise ValueError('Head last.pt and best.pt use different data.')
        if saved['epoch']+1 < config.get('epochs', 30) and saved.get('bad_epochs', 0) < config.get('patience', 8):
            return 'resume', config
    return 'reuse', config


def fresh_model_folder(runs, folder):
    if folder.exists() and any(folder.iterdir()):
        return runs/'auto_models'/(folder.name+'_'+str(time.time_ns()))
    return folder


def matching_metrics(folder, fingerprint, weights):
    try:
        metrics = read_json(folder/'metrics.json')
        return metrics.get('dataset_fingerprint') == fingerprint and metrics.get('weights_sha256') == sha256(weights)
    except (FileNotFoundError, ValueError, KeyError):
        return False


def main(argv=None):
    parser = argparse.ArgumentParser(description='Automatically complete TV1/TV2/TV3 run; preserve trained checkpoints.')
    parser.add_argument('--base', type=Path, default=Path('/content/drive/MyDrive/TV2_Huy'))
    parser.add_argument('--run-name', default='helmet_pilot_01')
    parser.add_argument('--data', type=Path, default=PROJECT/'data/tv2_prepared_pilot')
    parser.add_argument('--annotations', type=Path, help='Reviewed source annotations; export and prepare this dataset instead of the bundled pilot.')
    parser.add_argument('--profile', choices=['legacy', 'finetune_v4'], default='legacy')
    parser.add_argument('--device', default='auto')
    parser.add_argument('--det-epochs', type=int, default=50)
    parser.add_argument('--head-epochs', type=int, default=30)
    parser.add_argument('--batch', type=int, default=4)
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--demo-limit', type=int, default=0, help='0: all test images; positive: explicitly partial demo coverage.')
    parser.add_argument('--input', type=Path, help='Optional new image or video, instead of test image demos.')
    parser.add_argument('--max-frames', type=int, default=0)
    parser.add_argument('--full-package', action='store_true', help='Include checkpoints; default report ZIP omits .pt files.')
    args = parser.parse_args(argv)
    if (Path(args.run_name).name != args.run_name or args.run_name in ('', '.', '..')
            or min(args.det_epochs, args.head_epochs, args.batch) < 1 or args.imgsz < 32 or args.demo_limit < 0 or args.max_frames < 0):
        parser.error('Invalid run name/epoch/batch/image-size/limit.')
    import torch
    device = ('0' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device
    runs = (args.base/'runs'/args.run_name).resolve()
    runs.mkdir(parents=True, exist_ok=True)
    state_path = runs/'autorun_state.json'
    state = read_json(state_path) if state_path.is_file() else {}
    if state.get('profile', 'legacy') != args.profile and state:
        raise ValueError('Changed training profile: choose a NEW run-name to preserve comparisons.')
    state.update(status='RUNNING', code_version='finetune_v4', device=device, profile=args.profile)
    def save(stage):
        state['stage'] = stage
        write_json(state_path, state)
        print('\n===', stage, '===', flush=True)
    def run(*command):
        log = runs/'auto_logs'/(state['stage']+'_'+str(time.time_ns())+'.log')
        state['last_log'] = str(log)
        write_json(state_path, state)
        run_command(log, *command)
    try:
        save('data_audit')
        data, info = ensure_data(runs, args.data.resolve(), args.annotations)
        fingerprint = info['fingerprint']
        if state.get('dataset_fingerprint') not in (None, fingerprint):
            raise ValueError('This run-name was previously used with different data. Choose a new name.')
        state['dataset_fingerprint'] = fingerprint
        state['annotation_source'] = str(args.annotations.resolve() if args.annotations else PROJECT/'data/helmet_pilot/annotations.json')
        state['pilot_limitations'] = 'See annotation source review status. No measured accuracy improvement is assumed.'
        state.setdefault('models', {})
        for name, architecture in [('tv1_yolov8m', 'yolov8m'), ('baseline_yolov8n', 'yolov8n')]:
            save(name)
            folder = Path(state['models'].get(name, str(runs/name)))
            if not folder.resolve().is_relative_to(runs):
                raise ValueError('Model state path leaves the run directory.')
            action, config = detector_plan(folder, fingerprint, architecture)
            print('ACTION:', action, folder, flush=True)
            if action == 'new':
                folder = fresh_model_folder(runs, folder)
            state['models'][name] = str(folder)
            write_json(state_path, state)
            if action != 'reuse':
                command = ['-m', 'src.tv2.train_baseline', '--data', data, '--output', folder,
                           '--model', architecture, '--device', device, '--epochs', config.get('epochs', args.det_epochs),
                           '--batch', config.get('batch', args.batch), '--imgsz', config.get('imgsz', args.imgsz),
                           '--profile', args.profile]
                if action == 'resume':
                    command += ['--resume', folder/'weights/last.pt']
                run(*command)
            detector_plan(folder, fingerprint, architecture)
        save('head_training')
        folder = Path(state['models'].get('head', str(runs/'head')))
        if not folder.resolve().is_relative_to(runs):
            raise ValueError('Head state path leaves run directory.')
        action, config = head_plan(folder, fingerprint)
        print('ACTION:', action, folder, flush=True)
        if action == 'new':
            folder = fresh_model_folder(runs, folder)
        state['models']['head'] = str(folder)
        write_json(state_path, state)
        if action != 'reuse':
            signature = config.get('training_signature', {})
            command = ['-m', 'src.tv2.train_head', '--data', data, '--output', folder, '--device', device,
                       '--epochs', config.get('epochs', args.head_epochs), '--batch', signature.get('batch', 8),
                       '--lr', signature.get('lr', .0003), '--seed', signature.get('seed', 42),
                       '--image-size', signature.get('image_size', 224), '--patience', config.get('patience', 12 if args.profile == 'finetune_v4' else 8),
                       '--profile', args.profile]
            if action == 'resume':
                command += ['--resume', folder/'last.pt']
            run(*command)
        head_plan(folder, fingerprint)
        tv1 = Path(state['models']['tv1_yolov8m'])/'weights/best.pt'
        baseline = Path(state['models']['baseline_yolov8n'])/'weights/best.pt'
        head_raw = folder/'best.pt'
        code_hash = code_fingerprint()
        def stage(name, signature, required, command):
            destination, reused = choose_stage(runs/'auto_results', name, signature, required)
            if reused:
                print('REUSE completed stage:', destination, flush=True)
            else:
                run(*command(destination))
                complete_stage(destination, signature, required)
            return destination
        save('head_validation')
        old_val = runs/'eval_01/head_val'
        if matching_metrics(old_val, fingerprint, head_raw) and (old_val/'best_calibrated.pt').is_file():
            head_val = old_val
            print('REUSE verified previous validation:', head_val, flush=True)
        else:
            signature = {'data': fingerprint, 'weights': sha256(head_raw), 'code': code_hash}
            head_val = stage('head_val', signature, ['metrics.json', 'best_calibrated.pt'], lambda out: [
                '-m', 'src.tv2.evaluate_head', '--data', data, '--weights', head_raw, '--split', 'val',
                '--tune-threshold', '--output', out, '--device', device])
        head = head_val/'best_calibrated.pt'
        # Validate calibration checkpoint, not merely its filename.
        from src.tv2.model import load_checkpoint
        model, metadata = load_checkpoint(head)
        del model
        if metadata['dataset_fingerprint'] != fingerprint:
            raise ValueError('Calibration checkpoint uses another dataset.')
        save('head_test')
        old_test = runs/'eval_01/head_test'
        if matching_metrics(old_test, fingerprint, head):
            head_test = old_test
        else:
            signature = {'data': fingerprint, 'weights': sha256(head), 'code': code_hash}
            head_test = stage('head_test', signature, ['metrics.json', 'confusion_matrix.png'], lambda out: [
                '-m', 'src.tv2.evaluate_head', '--data', data, '--weights', head, '--split', 'test', '--output', out, '--device', device])
        save('comparison')
        signature = {'data': fingerprint, 'head': sha256(head), 'tv1': sha256(tv1), 'baseline': sha256(baseline),
                     'imgsz': args.imgsz, 'device': device, 'code': code_hash}
        comparison = stage('comparison', signature, ['comparison.csv', 'metrics.json', 'review_evidence.csv'], lambda out: [
            '-m', 'src.tv2.compare', '--data', data, '--baseline', baseline, '--head', head, '--detector', tv1,
            '--output', out, '--imgsz', args.imgsz, '--device', device])
        save('demo_with_person_recovery')
        person_weights = PROJECT/'weights/yolov8n.pt'
        from src.association.recovery import PersonRecovery
        recovery = PersonRecovery(person_weights, device, args.imgsz)
        del recovery
        if args.input:
            if not args.input.is_file():
                raise FileNotFoundError(args.input)
            inputs = [args.input.resolve()]
        else:
            records = [r for r in info['records'] if r['split'] == 'test']
            records = records[:args.demo_limit] if args.demo_limit else records
            inputs = [data/r['image'] for r in records]
        demos, coverage = [], []
        for image in inputs:
            is_image = image.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
            output_name = 'demo.jpg' if is_image else 'demo.mp4'
            signature = {'input': sha256(image), 'head': sha256(head), 'tv1': sha256(tv1), 'recovery': sha256(person_weights),
                         'imgsz': args.imgsz, 'max_frames': args.max_frames, 'code': code_hash}
            required = [output_name, 'demo.json' if is_image else 'demo.jsonl']
            output = stage('demo_'+image.stem, signature, required, lambda out: [
                '-m', 'src.tv2.demo', '--input', image, '--output', out/output_name, '--head', head, '--detector', tv1,
                '--person-model', person_weights, '--imgsz', args.imgsz, '--device', device, '--max-frames', args.max_frames])
            demos.append(str(output/output_name))
            json_file = output/required[1]
            if is_image:
                coverage.append({'input': str(image), **read_json(json_file)['coverage']})
            else:
                with json_file.open() as stream:
                    for line in stream:
                        result = json.loads(line)
                        coverage.append({'input': str(image), 'frame': result['frame'], **result['coverage']})
        save('package')
        from src.tv2.common import write_csv
        write_csv(runs/'demo_coverage.csv', coverage)
        write_json(runs/'demo_coverage.json', {'partial_demo': args.demo_limit > 0 or args.max_frames > 0,
                   'rows': coverage, 'note': 'Coverage is not accuracy. Recovery roles are unverified and excluded from five-class AP.'})
        state.update(comparison=str(comparison), head_test=str(head_test), head_val=str(head_val), demos=demos,
                     dataset_path=str(data), recovery_weights_sha256=sha256(person_weights))
        snapshot = runs/'code_used'
        shutil.copytree(PROJECT/'src', snapshot/'src', dirs_exist_ok=True, ignore=shutil.ignore_patterns('__pycache__'))
        shutil.copytree(PROJECT/'configs', snapshot/'configs', dirs_exist_ok=True)
        shutil.copy2(PROJECT/'requirements-tv2.txt', snapshot/'requirements-tv2.txt')
        shutil.copy2(data/'dataset.json', runs/'dataset_used.json')
        shutil.copy2(Path(state['annotation_source']), runs/'annotations_used.json')
        state.update(status='COMPLETE', stage='complete')
        write_json(state_path, state)
        archive = args.base/(args.run_name+('_ket_qua_day_du.zip' if args.full_package else '_ket_qua_nhe.zip'))
        archive.parent.mkdir(parents=True, exist_ok=True)
        temporary = archive.with_suffix('.tmp')
        with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_DEFLATED, allowZip64=True) as package:
            for path in sorted(runs.rglob('*')):
                if not path.is_file() or '__pycache__' in path.parts:
                    continue
                if not args.full_package and path.suffix.lower() in {'.pt', '.tmp', '.mp4', '.avi'}:
                    continue
                package.write(path, path.relative_to(runs))
        os.replace(temporary, archive)
        print('\nCOMPLETE. No missing results were bypassed. Report ZIP:', archive, flush=True)
        print('Demo files:', *demos, sep='\n')
        print('Small pilot dataset: REVIEW labels and predictions; this is not production accuracy.')
    except Exception as error:
        state.update(status='FAILED', error=str(error))
        write_json(state_path, state)
        print('STOPPED:', error, '\nState/logs preserved in:', runs, flush=True)
        raise


if __name__ == '__main__':
    main()
