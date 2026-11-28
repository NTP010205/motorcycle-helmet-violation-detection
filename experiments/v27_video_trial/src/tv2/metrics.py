from __future__ import annotations

import math

from .common import NAMES


def iou(a, b):
    intersection = max(0., min(a[2], b[2])-max(a[0], b[0]))*max(0., min(a[3], b[3])-max(a[1], b[1]))
    union = (a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-intersection
    return intersection/union if union > 0 else 0.


def evaluate_map50(records, predictions, operating_threshold=.25):
    """Shared AP50: global score sort, one-to-one match, 101 recall levels.

    predictions: image_id -> [{'class_id': int, 'bbox': xyxy, 'conf': float}].
    AP=None for classes without GT. This definition is not claimed bit-identical
    to Ultralytics' trapezoidal AP integration.
    """
    if not records or not 0 <= operating_threshold <= 1:
        raise ValueError('Cần tập dữ liệu không rỗng và operating_threshold hợp lệ.')
    ids = {r['id'] for r in records}
    if len(ids) != len(records) or set(predictions) != ids:
        raise ValueError('Predictions phải có đúng một mục cho mọi ảnh, kể cả ảnh không phát hiện.')
    for items in predictions.values():
        for p in items:
            if isinstance(p['class_id'], bool) or p['class_id'] not in range(5):
                raise ValueError('Class ID ngoài 0..4.')
            if not math.isfinite(p['conf']) or not 0 <= p['conf'] <= 1:
                raise ValueError('Confidence ngoài [0,1].')
            if len(p['bbox']) != 4 or not all(math.isfinite(x) for x in p['bbox']) or p['bbox'][2] <= p['bbox'][0] or p['bbox'][3] <= p['bbox'][1]:
                raise ValueError('Bounding box không hợp lệ.')
    per_class = {}
    for c, name in enumerate(NAMES):
        gt = {r['id']: [b['bbox'] for b in r['boxes'] if b['class_id']==c] for r in records}
        support = sum(len(b) for b in gt.values())
        detected = sorted([(p['conf'], image_id, p['bbox']) for image_id, items in predictions.items()
                           for p in items if p['class_id']==c], key=lambda v: -v[0])
        matched = {key: set() for key in gt}
        tp, fp, precisions, recalls = 0, 0, [], []
        op_tp, op_fp = 0, 0
        for score, key, box in detected:
            candidates = [(iou(box, target), j) for j, target in enumerate(gt[key]) if j not in matched[key]]
            overlap, index = max(candidates, default=(0., -1))
            correct = overlap >= .5
            if correct:
                matched[key].add(index)
                tp += 1
            else:
                fp += 1
            precisions.append(tp/(tp+fp))
            recalls.append(tp/support if support else 0.)
            if score >= operating_threshold:
                op_tp += int(correct)
                op_fp += int(not correct)
        ap = sum(max((p for p, r in zip(precisions, recalls) if r >= level/100), default=0.)
                 for level in range(101))/101 if support else None
        per_class[name] = {'support': support, 'predictions': len(detected), 'ap50_101': ap,
                           'precision_at_threshold': op_tp/(op_tp+op_fp) if op_tp+op_fp else (0. if support else None),
                           'recall_at_threshold': op_tp/support if support else None,
                           'tp_at_threshold': op_tp, 'fp_at_threshold': op_fp,
                           'fn_at_threshold': support-op_tp}
    aps = [x['ap50_101'] for x in per_class.values() if x['ap50_101'] is not None]
    return {'mAP50_101': sum(aps)/len(aps) if aps else None, 'evaluated_classes': len(aps),
            'total_classes': 5, 'images': len(records), 'operating_threshold': operating_threshold,
            'per_class': per_class, 'definition': 'IoU>=0.5, 101-point interpolated precision, mean over GT-supported classes'}


def flatten_analysis(result):
    """Keep REVIEW and unassigned people; never silently exclude hard cases."""
    items = [{'class_id': 0, 'bbox': b['bbox'], 'conf': b['conf']} for b in result['bikes']]
    riders = [r for b in result['bikes'] for r in b['riders']] + list(result.get('unassigned_riders', []))
    for r in riders:
        if r['role'] not in ('driver', 'p1'):
            raise ValueError('Evaluator 5 lớp chỉ hỗ trợ driver/p1.')
        c = (3 if r['helmet'] else 4) if r['role'] == 'driver' else (1 if r['helmet'] else 2)
        items.append({'class_id': c, 'bbox': r['bbox'], 'conf': r['conf']})
    return items
