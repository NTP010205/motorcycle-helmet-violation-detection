"""Merge human-reviewed train/validation additions; preserve existing test membership."""
import argparse
import copy
from pathlib import Path
import shutil
from src.tv2.common import read_json, write_json, sha256
from src.tv1_data.export import validate


def merge(base, extra, output):
    base, extra, output = Path(base).resolve(), Path(extra).resolve(), Path(output).resolve()
    original, accepted = validate(base)
    additions = read_json(extra)
    if output.exists():
        raise FileExistsError('Choose a new merge output; source labels are never overwritten.')
    used = {r['id'] for r in original['images']}
    videos = {r['video'] for r in original['images']}
    hashes = {r['image_sha256'] for r in original['images']}
    selected = []
    for item in additions['images']:
        if item.get('review_status') != 'human_reviewed':
            continue
        if item['split'] not in ('train', 'val'):
            raise ValueError('This upgrade only accepts train/val additions. Keep test separate.')
        if item['id'] in used or item['video'] in videos or item['image_sha256'] in hashes:
            raise ValueError('Duplicate id/video/image in additions: '+item['id'])
        source = (extra.parent/item['image']).resolve()
        if not source.is_relative_to(extra.parent) or sha256(source) != item['image_sha256']:
            raise ValueError('Invalid source image/hash')
        selected.append((item, source))
        used.add(item['id']); hashes.add(item['image_sha256'])
    if not selected:
        raise ValueError('No human_reviewed additions. Open the review HTML, draw/check labels and export JSON first.')
    result = copy.deepcopy(original)
    result['images'] = []
    result['annotation_origin'] = str(original.get('annotation_origin', ''))+'; additions independently marked human_reviewed'
    for item, source in accepted+selected:
        item = copy.deepcopy(item)
        target = Path('images')/(item['id']+source.suffix)
        (output/target).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, output/target)
        item['image'] = target.as_posix()
        result['images'].append(item)
    result['upgrade_note'] = 'Old pilot test preserved; it has already been inspected during development. Use an additional untouched holdout for final claims.'
    write_json(output/'annotations.json', result)
    validate(output/'annotations.json')
    print('Merged:', len(accepted), '+', len(selected), 'images. Test membership unchanged.')
    return output/'annotations.json'


if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('--base', type=Path, required=True);p.add_argument('--extra', type=Path, required=True);p.add_argument('--output', type=Path, required=True)
    a=p.parse_args();merge(a.base,a.extra,a.output)
