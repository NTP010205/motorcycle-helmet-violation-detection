"""Explicit recovery of missing people; never invent driver/passenger roles."""
from __future__ import annotations
import copy
import math
from src.tv2.common import crop_box
from src.detector.geometry import clipped_box, prediction_items


def iou(a, b):
    area = max(0., min(a[2], b[2])-max(a[0], b[0]))*max(0., min(a[3], b[3])-max(a[1], b[1]))
    total = (a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-area
    return area/total if total > 0 else 0.


def same_person(a, b):
    if iou(a, b) < .5:
        return False
    width = min(a[2]-a[0], b[2]-b[0])
    return abs((a[0]+a[2]-b[0]-b[2])/2) < .18*width


def head_belongs_to_person(head, person):
    """Match a TV1 head-region box to an upper COCO full-person box."""
    hx = (head[0] + head[2]) / 2
    hy = (head[1] + head[3]) / 2
    pw, ph = person[2] - person[0], person[3] - person[1]
    if pw <= 0 or ph <= 0:
        return False
    expanded_left, expanded_right = person[0] - .15*pw, person[2] + .15*pw
    upper_bottom = person[1] + .55*ph
    if not (expanded_left <= hx <= expanded_right and person[1] - .05*ph <= hy <= upper_bottom):
        return False
    ix1, iy1 = max(head[0], person[0]), max(head[1], person[1])
    ix2, iy2 = min(head[2], person[2]), min(head[3], upper_bottom)
    intersection = max(0., ix2-ix1)*max(0., iy2-iy1)
    head_area = max(0., head[2]-head[0])*max(0., head[3]-head[1])
    return head_area > 0 and intersection/head_area >= .45


def head_check(frame, box, classifier):
    xyxy = crop_box(box, frame.shape[1], frame.shape[0], classifier.crop_ratio)
    x1, y1, x2, y2 = xyxy
    if x2-x1 < 12 or y2-y1 < 12:
        return {'status': 'invalid_crop', 'crop_bbox': list(xyxy)}
    result = classifier(frame[y1:y2, x1:x2])
    score = float(result['conf'])
    if not isinstance(result['helmet'], bool) or not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError('Head classifier returned invalid output.')
    return {'status': 'ok', 'helmet': result['helmet'], 'conf': score, 'crop_bbox': list(xyxy)}


def candidate_score(person, bike):
    pw, ph = person[2]-person[0], person[3]-person[1]
    bw, bh = bike[2]-bike[0], bike[3]-bike[1]
    overlap = max(0., min(person[2], bike[2])-max(person[0], bike[0]))/min(pw, bw)
    foot = (person[3]-bike[1])/bh
    if overlap < .25 or not -.15 <= foot <= 1.25 or person[1] > bike[3]:
        return None
    gap = abs((person[0]+person[2]-bike[0]-bike[2])/2)/max(pw, bw)
    return .7*overlap+.3*max(0., 1-gap)


def recover_people(
    primary,
    frame,
    proposals,
    classifier,
    *,
    classify_recovered=True,
    primary_boxes_are_heads=False,
):
    result = copy.deepcopy(primary)
    existing = [r for b in result['bikes'] for r in b['riders']] + list(result.get('unassigned_riders', []))
    for person in existing:
        if 'head_check' not in person and classifier is not None:
            person['head_check'] = head_check(frame, person['bbox'], classifier)
        elif person['head_check'].get('status') == 'error':
            # Keep the explicit error for REVIEW; recovery must not convert it
            # into either a helmet decision or a pipeline-wide false success.
            pass
        elif 'crop_bbox' not in person['head_check']:
            person['head_check']['crop_bbox'] = list(crop_box(person['bbox'], frame.shape[1], frame.shape[0], classifier.crop_ratio))
    for bike in result['bikes']:
        bike['recovered_riders'] = []
    result['recovered_unassigned_people'] = []
    accepted, duplicates = [], 0
    for proposal in sorted(proposals, key=lambda p: -p['conf']):
        if not math.isfinite(proposal['conf']) or not 0 <= proposal['conf'] <= 1:
            raise ValueError('Invalid recovery confidence.')
        box = clipped_box(proposal['bbox'], frame.shape[1], frame.shape[0])
        if box is None:
            continue
        duplicate_primary = any(
            same_person(box, p['bbox'])
            or (primary_boxes_are_heads and head_belongs_to_person(p['bbox'], box))
            for p in existing
        )
        if duplicate_primary or any(same_person(box, p['bbox']) for p in accepted):
            duplicates += 1
            continue
        if classify_recovered:
            if classifier is None:
                raise ValueError('classifier is required when classify_recovered=True')
            recovered_head_check = head_check(frame, box, classifier)
        else:
            recovered_head_check = {
                'status': 'head_locator_unavailable',
                'helmet': None,
                'conf': None,
                'person_bbox': list(box),
                'provenance': 'coco_person_bbox_only_tv2_not_run',
            }
        person = {'role': 'unknown', 'bbox': box, 'conf': proposal['conf'],
                  'source': 'coco_person_recovery', 'needs_review': True,
                  'head_check': recovered_head_check}
        accepted.append(person)
        scores = [(candidate_score(box, b['bbox']), i) for i, b in enumerate(result['bikes'])]
        scores = sorted([(s, i) for s, i in scores if s is not None], reverse=True)
        if not scores or (len(scores) > 1 and scores[0][0]-scores[1][0] < .1):
            person['reason'] = 'no_unambiguous_bike'
            result['recovered_unassigned_people'].append(person)
            continue
        bike = result['bikes'][scores[0][1]]
        bike['recovered_riders'].append(person)
        # Recovery may locate a person but cannot establish their riding role.
        bike['needs_review'] = True
        bike['verdict'] = 'review'
        bike['review_reasons'] = sorted(set([r.replace('no_rider_detected', 'no_primary_rider_detected') for r in bike['review_reasons']]+['recovered_person_role_unverified']))
    people = existing+accepted
    result['coverage'] = {
        'primary_people': len(existing), 'recovered_people': len(accepted),
        'head_calls_ok': sum(p.get('head_check', {}).get('status') == 'ok' for p in people),
        'head_crops_unavailable': sum(p.get('head_check', {}).get('status') != 'ok' for p in people),
        'recovery_duplicates_discarded': duplicates,
        'assessment': 'head_checks_available' if any(p.get('head_check', {}).get('status') == 'ok' for p in people) else 'not_assessed_no_usable_person_crop',
        'recovery_roles_verified': False,
    }
    return result


class PersonRecovery:
    def __init__(self, weights='yolov8n.pt', device='cpu', imgsz=640, conf=.25):
        from ultralytics import YOLO
        self.model = YOLO(str(weights))
        if self.model.names.get(0) != 'person' or self.model.names.get(3) != 'motorcycle':
            raise ValueError('Recovery needs an original COCO person/motorcycle checkpoint, not the five-class fine-tuned model.')
        self.device, self.imgsz, self.conf = device, imgsz, conf

    def detect(self, frame, bikes):
        result = self.model.predict(frame, conf=self.conf, classes=[0, 3], imgsz=self.imgsz, device=self.device, verbose=False)[0]
        objects, discarded = prediction_items(result, frame.shape[1], frame.shape[0], {0, 3})
        people = [p for p in objects if p['class_id'] == 0]
        detected_bikes = [p for p in objects if p['class_id'] == 3]
        # Run person detection again on motorcycle ROIs; NMS is done by recover_people.
        for bike in bikes[:8]:
            x1, y1, x2, y2 = bike['bbox']
            w, h = x2-x1, y2-y1
            roi = clipped_box([x1-.25*w, y1-1.4*h, x2+.25*w, y2+.1*h], frame.shape[1], frame.shape[0])
            if roi is None:
                continue
            left, top, right, bottom = map(int, roi)
            image = frame[top:bottom, left:right]
            if min(image.shape[:2]) < 32:
                continue
            prediction = self.model.predict(image, conf=self.conf, classes=[0], imgsz=self.imgsz, device=self.device, verbose=False)[0]
            rows, skipped = prediction_items(prediction, image.shape[1], image.shape[0], {0})
            discarded += skipped
            for row in rows:
                a, b, c, d = row['bbox']
                people.append({**row, 'bbox': [a+left, b+top, c+left, d+top]})
        return people, detected_bikes, discarded
