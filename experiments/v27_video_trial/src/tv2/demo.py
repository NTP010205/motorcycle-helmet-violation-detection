from __future__ import annotations
import argparse
import json
import math
from dataclasses import replace
from pathlib import Path
from src.pipeline import analyze
from src.tv2.common import crop_box


def analyze_with_head(frame, classifier, **kwargs):
    from src.association import load_config
    config = replace(load_config(), head_crop_height_ratio=classifier.crop_ratio)
    result = analyze(frame, head_classifier=classifier, config=config, **kwargs)
    result['tv2'] = {'enabled': True, 'policy': 'review', 'crop_ratio': classifier.crop_ratio,
                     'no_helmet_threshold': classifier.threshold}
    return result


def all_people(result):
    return ([r for b in result['bikes'] for r in b['riders']+b.get('recovered_riders', [])]
            + result.get('unassigned_riders', [])+result.get('recovered_unassigned_people', []))


def render_size(width, height):
    return width+width % 2, height+105+(height+105) % 2


def draw_result(frame, result):
    import cv2
    from src.tv3_demo import draw_analysis
    output = draw_analysis(frame, result)
    for number, person in enumerate(all_people(result), 1):
        check = person.get('head_check', {})
        x1, y1, x2, y2 = map(int, person['bbox'])
        if person.get('source') == 'coco_person_recovery' or person in result.get('unassigned_riders', []):
            cv2.rectangle(output, (x1, y1), (x2, y2), (220, 180, 30), 2)
            cv2.putText(output, f'Person {number}: role/bike REVIEW', (x1, max(13, y1-4)),
                        cv2.FONT_HERSHEY_SIMPLEX, .36, (220, 180, 30), 1)
        if check.get('status') != 'ok':
            continue
        crop = check.get('crop_bbox') or crop_box(person['bbox'], frame.shape[1], frame.shape[0], result['tv2']['crop_ratio'])
        a, b, c, d = map(int, crop)
        cv2.rectangle(output, (a, b), (c, d), (40, 220, 255), 2)
        label = 'helmet' if check['helmet'] else 'no helmet'
        if check['conf'] < .75:
            label += ' (uncertain)'
        cv2.putText(output, f'TV2 crop: {label} {check["conf"]:.2f}', (a, min(frame.shape[0]-4, max(14, d-4))),
                    cv2.FONT_HERSHEY_SIMPLEX, .35, (30, 60, 220), 1)
    width, height = render_size(frame.shape[1], frame.shape[0])
    output = cv2.copyMakeBorder(output, 0, height-frame.shape[0], 0, width-frame.shape[1], cv2.BORDER_CONSTANT, value=(245, 245, 245))
    coverage = result['coverage']
    lines = [f'People TV1: {coverage["primary_people"]}; recovery: {coverage["recovered_people"]}; TV2 checked: {coverage["head_calls_ok"]}',
             'Yellow box = TV2 crop, not a separately detected head box.',
             'Recovered people: riding role unverified; REVIEW.',
             'No usable person crop: NOT ASSESSED.' if not coverage['head_calls_ok'] else 'Pilot model: review predictions before drawing conclusions.']
    for i, line in enumerate(lines):
        cv2.putText(output, line, (5, frame.shape[0]+20+i*23), cv2.FONT_HERSHEY_SIMPLEX, .34, (40, 40, 40), 1)
    return output


def main(argv=None):
    import cv2
    from src.head_cls import HeadClassifier
    from src.detector.detect import HelmetDetector, DEFAULT_WEIGHTS
    from src.association.recovery import PersonRecovery, recover_people
    parser = argparse.ArgumentParser(description='TV1 + TV3 + TV2 with explicit COCO person recovery and visible head crops.')
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--head', type=Path, default=Path('runs/tv2/head/best.pt'))
    parser.add_argument('--detector', type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument('--person-model', type=Path, default=Path('weights/yolov8n.pt'))
    parser.add_argument('--no-person-recovery', action='store_true')
    parser.add_argument('--person-conf', type=float, default=.25)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--conf', type=float, default=.25)
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--stride', type=int, default=1)
    parser.add_argument('--max-frames', type=int, default=0)
    args = parser.parse_args(argv)
    if args.stride < 1 or args.max_frames < 0 or not 0 <= args.conf <= 1 or not 0 < args.person_conf <= 1:
        parser.error('Invalid stride/frame/conf settings.')
    if not args.input.is_file():
        parser.error('Input image/video not found.')
    is_image = args.input.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
    if (is_image and args.output.suffix.lower() not in {'.jpg', '.jpeg', '.png'}) or (not is_image and args.output.suffix.lower() != '.mp4'):
        parser.error('Image output: .jpg/.png; video output: .mp4.')
    json_path = args.output.with_suffix('.json' if is_image else '.jsonl')
    if args.output.exists() or json_path.exists():
        parser.error('Output already exists; choose a fresh name.')
    classifier = HeadClassifier(args.head, args.device)
    detector = HelmetDetector(args.detector, imgsz=args.imgsz, device=args.device)
    recovery = None
    if not args.no_person_recovery:
        args.person_model.parent.mkdir(parents=True, exist_ok=True)
        recovery = PersonRecovery(args.person_model, args.device, args.imgsz, args.person_conf)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def process(frame, **kwargs):
        result = analyze_with_head(frame, classifier, detector=detector.detect, conf=args.conf, **kwargs)
        proposals, bikes, discarded = recovery.detect(frame, result['bikes']) if recovery else ([], [], 0)
        if not result['bikes']:
            for bike in bikes:
                result['bikes'].append({'bbox': bike['bbox'], 'conf': bike['conf'], 'source': 'coco_motorcycle_recovery',
                                        'riders': [], 'violation': False, 'needs_review': True, 'verdict': 'review',
                                        'review_reasons': ['motorcycle_recovered_not_primary']})
        result = recover_people(result, frame, proposals, classifier)
        result['tv2']['person_recovery_enabled'] = recovery is not None
        result['tv2']['person_recovery_weights'] = str(args.person_model) if recovery else None
        result['tv2']['person_conf'] = args.person_conf
        result['discarded_zero_area_boxes'] = {'tv1': getattr(detector, 'last_discarded_boxes', 0), 'recovery': discarded}
        return draw_result(frame, result), result

    if is_image:
        frame = cv2.imread(str(args.input))
        if frame is None:
            raise ValueError('Cannot decode image.')
        output, result = process(frame)
        if not cv2.imwrite(str(args.output), output):
            raise IOError('Cannot write annotated image.')
        json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
        print(json.dumps(result['coverage'], ensure_ascii=False))
    else:
        cap = cv2.VideoCapture(str(args.input))
        if not cap.isOpened():
            raise ValueError('Cannot open video.')
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            cap.release()
            raise ValueError('Unknown video FPS; convert input first.')
        size = render_size(int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*'mp4v'), fps/args.stride, size)
        if not writer.isOpened():
            cap.release()
            raise RuntimeError('Cannot create MP4 output.')
        index, count = 0, 0
        try:
            with json_path.open('w', encoding='utf-8') as stream:
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    index += 1
                    if (index-1) % args.stride:
                        continue
                    output, result = process(frame, frame_index=index, fps=fps)
                    writer.write(output)
                    stream.write(json.dumps(result, ensure_ascii=False)+'\n')
                    stream.flush()
                    count += 1
                    if args.max_frames and count >= args.max_frames:
                        break
        finally:
            cap.release()
            writer.release()
        if not count:
            raise ValueError('No readable video frames.')
    print(f'Saved {args.output} and {json_path}')


if __name__ == '__main__':
    main()
