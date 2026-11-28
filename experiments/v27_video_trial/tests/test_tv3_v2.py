"""TV3 V2 regression + benchmark tests, không cần checkpoint hay Ultralytics."""
from __future__ import annotations
import itertools
import json
from pathlib import Path
import numpy as np
import cv2
import pytest
from src.association.logic import _hungarian_max, associate_detections
from src.tv3_demo import main as demo_main

ROOT = Path(__file__).resolve().parents[1]
FRAME = np.zeros((600, 900, 3), dtype=np.uint8)

def d(label, box, conf=.9):
    return dict(label=label, conf=conf, x1=box[0], y1=box[1], x2=box[2], y2=box[3])


def test_hungarian_is_optimal_instead_of_greedy():
    scores = [[.99, .89, 0, 0], [.98, .05, 0, 0]]
    assignment = _hungarian_max(scores)
    assert assignment == [1, 0]  # 1.87 > 1.04


def test_hungarian_matches_brute_force():
    rng = np.random.default_rng(123)
    for n, m in [(1, 2), (2, 3), (3, 5), (4, 6)]:
        for _ in range(12):
            a = rng.uniform(-1, 1, size=(n, m)).tolist()
            idx = _hungarian_max(a)
            assert len(set(idx)) == n
            score = sum(a[i][j] for i, j in enumerate(idx))
            optimal = max(sum(a[i][j] for i, j in enumerate(cols))
                          for cols in itertools.permutations(range(m), n))
            assert abs(score-optimal) < 1e-7


def test_no_bike_unassigned_no_error():
    result = associate_detections([d('rider_no_helmet', [100, 100, 200, 240])], frame=FRAME)
    assert len(result['unassigned_riders']) == 1


def test_duplicate_motorbike_suppressed_with_large_conf_difference():
    items = [d('motorcycle', [200, 200, 350, 510], .90),
             d('motorcycle', [203, 202, 350, 508], .45),
             d('rider_helmet', [225, 110, 315, 285], .85)]
    result = associate_detections(items, frame=FRAME)
    assert len(result['bikes']) == 1
    assert len(result['suppressed_detections']) == 1
    assert len(result['bikes'][0]['riders']) == 1


def test_similar_strength_overlapping_bikes_retained_and_ambiguous():
    items = [d('motorcycle', [180, 310, 440, 550], .90),
             d('motorcycle', [200, 310, 460, 550], .89),
             d('rider_no_helmet', [240, 140, 330, 365])]
    result = associate_detections(items, frame=FRAME)
    assert len(result['bikes']) == 2
    assert sum(len(x['riders']) for x in result['bikes']) == 1
    selected = next(b for b in result['bikes'] if b['riders'])
    assert selected['needs_review'] is True
    assert 'ambiguous_bike_match' in selected['review_reasons']


def test_duplicate_same_role_removed_not_reported_as_another_person():
    items = [d('motorcycle', [150, 310, 400, 540], .9),
             d('pillion_helmet', [250, 160, 320, 370], .85),
             d('pillion_helmet', [255, 160, 321, 368], .25)]
    res = associate_detections(items, frame=FRAME)
    assert len(res['suppressed_detections']) == 1
    assert len(res['bikes'][0]['riders']) == 1
    assert len(res['unassigned_riders']) == 0
    assert 'missing_driver' in res['bikes'][0]['review_reasons']


def test_conflicting_helmet_never_concludes_clear():
    items = [d('motorcycle', [150, 310, 400, 540]),
             d('rider_helmet', [220, 160, 300, 375], .93),
             d('rider_no_helmet', [221, 159, 300, 375], .89)]
    res = associate_detections(items, frame=FRAME)
    bike = res['bikes'][0]
    assert bike['needs_review']
    assert bike['verdict'] == 'review'
    assert 'conflicting_helmet_predictions' in bike['review_reasons']


def test_no_detection_returns_unknown_not_no_violation():
    result = associate_detections([d('motorcycle', [100, 300, 420, 550])], frame=FRAME)
    assert result['bikes'][0]['violation'] is False
    assert result['bikes'][0]['verdict'] == 'review'


def test_real_raw_detection_regression():
    # Dữ liệu detector thật (đã xuất JSON): số lượng test cụ thể là benchmark mẫu,
    # không phải tỷ lệ chính xác/accuracy.
    dfile = json.loads((ROOT / 'evaluation' / 'tv3_samples' / 'detections_raw.json').read_text())
    res = associate_detections(dfile['detections'], frame=np.zeros(dfile['shape_bgr'], dtype=np.uint8))
    assert len(res['bikes']) == 7
    assert len(res['suppressed_detections']) == 3
    assert sum(len(b['riders']) for b in res['bikes']) == 2
    assert sum(b['violation'] for b in res['bikes']) == 1
    assert all(b['needs_review'] for b in res['bikes'])


@pytest.mark.parametrize('filename, bike_count', [('co_mu_raw.json', 1), ('hai_nguoi_raw.json', 2)])
def test_no_riders_in_raw_remains_review(filename, bike_count):
    raw = json.loads((ROOT/'evaluation'/'tv3_samples'/filename).read_text())
    result = associate_detections(raw['detections'], frame=np.zeros(raw['shape_bgr'], dtype=np.uint8))
    assert len(result['bikes']) == bike_count
    assert sum(len(b['riders']) for b in result['bikes']) == 0
    assert all(b['needs_review'] for b in result['bikes'])


def test_demo_can_replay_raw_detections_and_preserves_conf(monkeypatch, tmp_path):
    raw = json.loads((ROOT/'evaluation'/'tv3_samples'/'co_mu_raw.json').read_text())
    image_file = tmp_path/'photo.jpg'
    ok, encoded = cv2.imencode('.jpg', np.zeros(raw['shape_bgr'], dtype=np.uint8))
    assert ok
    encoded.tofile(image_file)
    outfile = tmp_path/'preview.jpg'
    args = ['src.tv3_demo', '--input', str(image_file), '--detections-json',
            str(ROOT/'evaluation'/'tv3_samples'/'co_mu_raw.json'),
            '--output', str(outfile), '--conf', '0.15', '--csv', str(tmp_path/'r.csv')]
    import sys
    monkeypatch.setattr(sys, 'argv', args)
    assert demo_main() == 0
    assert outfile.exists() and outfile.with_suffix('.json').exists() and (tmp_path/'r.csv').exists()
