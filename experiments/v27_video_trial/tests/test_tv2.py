import csv
import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from src.tv2.common import NAMES, classification_metrics, crop_box, read_yolo, write_csv
from src.tv2.data import make_manifest, prepare, validate_manifest
from src.tv2.metrics import evaluate_map50, flatten_analysis
from src.tv2.evaluate_head import best_threshold


def fixture_dataset(root):
    rows = []
    for s, split in enumerate(('train', 'val', 'test')):
        for i in range(2):
            (root/'images'/split).mkdir(parents=True, exist_ok=True)
            (root/'labels'/split).mkdir(parents=True, exist_ok=True)
            image = root/'images'/split/f'video_{s}_{i}.png'
            label = root/'labels'/split/f'video_{s}_{i}.txt'
            array = np.random.default_rng(s*10+i).integers(0, 256, (128, 128, 3), dtype=np.uint8)
            Image.fromarray(array).save(image)
            label.write_text('0 .5 .75 .9 .45\n1 .2 .4 .25 .7\n2 .4 .4 .25 .7\n3 .6 .4 .25 .7\n4 .8 .4 .25 .7\n')
            rows.append({'image': str(image), 'label': str(label), 'group_id': f'video_{s}', 'split': split})
    manifest = root/'manifest.csv'
    write_csv(manifest, rows)
    (root/'data.yaml').write_text(yaml.safe_dump({'path': '.', 'train': 'images/train', 'val': 'images/val',
                                                'test': 'images/test', 'names': NAMES}))
    return manifest, rows


def test_prepare_portable_mapping_and_preview(tmp_path):
    manifest, rows = fixture_dataset(tmp_path/'source')
    info = prepare(manifest, tmp_path/'prepared')
    assert len(info['records']) == 6
    assert info['summary']['train']['head_classes'] == {'helmet': 4, 'no_helmet': 4}
    assert (tmp_path/'prepared/preview_train.jpg').is_file()
    assert len(list((tmp_path/'prepared/head_cls').rglob('*.jpg'))) == 24
    with (tmp_path/'prepared/crops.csv').open(encoding='utf-8-sig') as f:
        crops = list(csv.DictReader(f))
    assert len({r['group_id'] for r in crops}) == 3
    assert all(not Path(r['image']).is_absolute() for r in info['records'])


def test_group_leakage_rejected(tmp_path):
    manifest, rows = fixture_dataset(tmp_path)
    rows[2]['group_id'] = rows[0]['group_id']
    write_csv(manifest, rows)
    with pytest.raises(ValueError, match='group'):
        validate_manifest(manifest)


def test_same_pixels_other_file_rejected(tmp_path):
    manifest, rows = fixture_dataset(tmp_path)
    with Image.open(rows[0]['image']) as im:
        im.save(rows[2]['image'], compress_level=0)
    with pytest.raises(ValueError, match='trùng nội dung'):
        validate_manifest(manifest)


def test_blank_group_rejected(tmp_path):
    manifest, rows = fixture_dataset(tmp_path)
    rows[0]['group_id'] = ''
    write_csv(manifest, rows)
    with pytest.raises(ValueError, match='group_id'):
        validate_manifest(manifest)


def test_missing_label_not_silent_background(tmp_path):
    manifest, rows = fixture_dataset(tmp_path)
    Path(rows[0]['label']).unlink()
    with pytest.raises(FileNotFoundError):
        validate_manifest(manifest)


def test_manifest_regex_preserves_splits(tmp_path):
    fixture_dataset(tmp_path)
    rows = make_manifest(tmp_path/'data.yaml', tmp_path/'generated.csv', r'^(video_\d+)_')
    assert {r['group_id'] for r in rows} == {'video_0', 'video_1', 'video_2'}
    assert all(not Path(r['image']).is_absolute() for r in rows)
    assert len(validate_manifest(tmp_path/'generated.csv')) == 6


@pytest.mark.parametrize('text', ['5 .5 .5 .2 .2', '3 nan .5 .2 .2', '1 .5 .5 0 .2', '1 .5 .5 .2 .2 .3'])
def test_invalid_yolo_label(tmp_path, text):
    path = tmp_path/'label.txt'
    path.write_text(text)
    with pytest.raises(ValueError):
        read_yolo(path, 100, 100)


def test_crop_matches_tv3_rounding():
    assert crop_box([10.7, 20.8, 50.2, 100.1], 200, 200) == (10, 20, 51, 55)


def test_classification_confusion_and_missing_class():
    metric = classification_metrics([0, 0, 1, 1], [0, 1, 1, 1])
    assert metric['confusion_matrix'] == [[1, 1], [0, 2]]
    assert metric['accuracy'] == .75
    assert metric['per_class']['no_helmet']['recall'] == 1
    missing = classification_metrics([0], [0])
    assert missing['per_class']['no_helmet']['f1'] is None


def test_threshold_tuning_on_known_probabilities():
    assert .25 < best_threshold([0, 0, 1, 1], [.1, .25, .4, .45]) <= .4


def gt():
    return [{'id': 'a', 'boxes': [{'class_id': 4, 'bbox': [0, 0, 20, 20]}]}, {'id': 'b', 'boxes': []}]


def test_ap_perfect_and_absent_class():
    pred = {'a': [{'class_id': 4, 'bbox': [0, 0, 20, 20], 'conf': .9}], 'b': []}
    result = evaluate_map50(gt(), pred)
    assert result['mAP50_101'] == 1
    assert result['evaluated_classes'] == 1
    assert result['per_class']['motorcycle']['ap50_101'] is None


def test_ap_high_score_false_positive_and_duplicate():
    det = {'class_id': 4, 'bbox': [0, 0, 20, 20], 'conf': .9}
    pred = {'a': [det, {**det, 'conf': .8}], 'b': [{**det, 'conf': .99}]}
    result = evaluate_map50(gt(), pred)
    assert result['mAP50_101'] == .5
    assert result['per_class']['rider_no_helmet']['fp_at_threshold'] == 2
    assert result['per_class']['rider_no_helmet']['tp_at_threshold'] == 1


def test_no_detections_and_missing_image():
    result = evaluate_map50(gt(), {'a': [], 'b': []})
    assert result['mAP50_101'] == 0
    with pytest.raises(ValueError):
        evaluate_map50(gt(), {'a': []})


def test_keep_review_and_unassigned():
    person = {'role': 'driver', 'helmet': False, 'bbox': [0, 0, 10, 10], 'conf': .8}
    result = {'bikes': [{'bbox': [0, 5, 20, 20], 'conf': .9, 'needs_review': True, 'riders': [person]}],
              'unassigned_riders': [{**person, 'role': 'p1'}]}
    assert [r['class_id'] for r in flatten_analysis(result)] == [0, 4, 2]


def test_classifier_contract_bgr_and_unchanged_input(tmp_path):
    torch = pytest.importorskip('torch')
    from src.head_cls import HeadClassifier
    from src.tv2.model import MEAN, STD, build_model, save_checkpoint
    model = build_model(False)
    with torch.no_grad():
        model.classifier[-1].weight.zero_()
        model.classifier[-1].bias.copy_(torch.tensor([-2., 2.]))
    path = tmp_path/'model.pt'
    save_checkpoint(path, {'architecture': 'mobilenet_v3_small', 'model_state': model.state_dict(),
                          'class_to_idx': {'helmet': 0, 'no_helmet': 1}, 'image_size': 64,
                          'normalize': {'mean': MEAN, 'std': STD}, 'crop_ratio': .42, 'threshold': .5})
    classifier = HeadClassifier(path, 'cpu')
    crop = np.zeros((40, 50, 3), dtype=np.uint8)
    crop[:, :, 0] = 255
    original = crop.copy()
    observed = []
    hook = classifier.model.register_forward_pre_hook(lambda module, inputs: observed.append(inputs[0].detach().clone()))
    result = classifier(crop)
    hook.remove()
    assert np.array_equal(original, crop)
    assert result['helmet'] is False and isinstance(result['conf'], float)
    assert .98 < result['conf'] < 1
    assert observed[0][0, 2, 0, 0] > 2  # BGR blue becomes RGB channel 2.
    assert observed[0][0, 0, 0, 0] < -2
    with pytest.raises(TypeError):
        classifier(crop.astype(float))
    with pytest.raises(ValueError):
        classifier(crop[:0])
    with torch.no_grad():
        classifier.model.classifier[-1].bias.fill_(float('nan'))
    with pytest.raises(ValueError, match='NaN'):
        classifier(crop)


def test_head_pipeline_preserves_review_semantics():
    from src.tv2.demo import analyze_with_head
    class Classifier:
        crop_ratio = .42
        threshold = .5
        def __call__(self, crop):
            return {'helmet': False, 'conf': .99}
    dets = [{'label': 'motorcycle', 'conf': .95, 'x1': 0, 'y1': 60, 'x2': 100, 'y2': 120},
            {'label': 'rider_helmet', 'conf': .95, 'x1': 25, 'y1': 10, 'x2': 70, 'y2': 85}]
    result = analyze_with_head(np.zeros((150, 150, 3), dtype=np.uint8), Classifier(), detector=lambda frame, conf: dets)
    bike = result['bikes'][0]
    assert bike['riders'][0]['helmet'] is True
    assert bike['riders'][0]['head_check']['helmet'] is False
    assert 'head_model_disagreement' in bike['review_reasons']
    assert bike['needs_review']
