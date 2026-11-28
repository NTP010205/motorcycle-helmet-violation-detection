"""Shared finite-value checks and clipping for real detector predictions."""
import math


def clipped_box(box, width, height):
    if len(box) != 4 or not all(math.isfinite(float(v)) for v in box):
        raise ValueError(f'Non-finite or malformed prediction box: {box}')
    x1, y1, x2, y2 = map(float, box)
    box = [max(0., min(x1, width)), max(0., min(y1, height)),
           max(0., min(x2, width)), max(0., min(y2, height))]
    return box if box[2] > box[0] and box[3] > box[1] else None


def prediction_items(result, width, height, classes=None):
    boxes = result.boxes
    rows, skipped = [], 0
    if boxes is None:
        return rows, skipped
    xyxy, scores, labels = boxes.xyxy.cpu().tolist(), boxes.conf.cpu().tolist(), boxes.cls.cpu().tolist()
    if not len(xyxy) == len(scores) == len(labels):
        raise ValueError('Inconsistent prediction tensor lengths.')
    for box, score, label in zip(xyxy, scores, labels):
        if not math.isfinite(label) or not float(label).is_integer():
            raise ValueError('Invalid predicted class ID.')
        if classes is not None and int(label) not in classes:
            raise ValueError('Predicted class outside configured mapping.')
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError('Invalid predicted confidence.')
        clipped = clipped_box(box, width, height)
        if clipped is None:
            skipped += 1
            continue
        rows.append({'class_id': int(label), 'bbox': clipped, 'conf': float(score)})
    return rows, skipped
