from __future__ import annotations
import argparse,csv,hashlib,json
from pathlib import Path
from PIL import Image
from src.tv1_data.export import validate
from src.tv2.common import crop_box,sha256,write_json
from src.tv2.data import validate_manifest

def audit(annotations,manifest,prepared,exclusions):
 source,accepted=validate(annotations);rows=validate_manifest(manifest);prepared=Path(prepared).resolve();info=json.loads((prepared/'dataset.json').read_text())
 if {r['image_sha256'] for r,_ in accepted}!={r['image_sha256'] for r in rows}:raise ValueError('Export differs from accepted source images')
 if len(rows)!=len(info['records']):raise ValueError('Prepared record count differs')
 fingerprint=hashlib.sha256()
 if exclusions:fingerprint.update(('head_exclusions='+sha256(Path(exclusions))+'\n').encode())
 records={r['id']:r for r in info['records']}
 for row in rows:
  fingerprint.update(f"{row['image_sha256']}:{row['label_sha256']}:{row['split']}:{row['group_id']}\n".encode());uid=hashlib.sha256(f"{row['group_id']}:{row['image_sha256']}".encode()).hexdigest()[:20];r=records[uid]
  if r['split']!=row['split'] or r['group_id']!=row['group_id']:raise ValueError('Prepared grouping changed')
  for k,digest in [('image',row['image_sha256']),('label',row['label_sha256'])]:
   path=(prepared/r[k]).resolve()
   if not path.is_relative_to(prepared) or sha256(path)!=digest:raise ValueError('Prepared bytes changed')
 fingerprint.update(f"crop_ratio={info['crop_ratio']};min_size={info['min_size']}".encode())
 if fingerprint.hexdigest()!=info['fingerprint']:raise ValueError('Dataset fingerprint changed')
 with (prepared/'crops.csv').open(encoding='utf-8-sig',newline='') as f:crops=list(csv.DictReader(f))
 for c in crops:
  r=records[c['source_id']];box=next(b for b in r['boxes'] if b['line']==int(c['label_line']))
  with Image.open(prepared/r['image']) as image:coords=crop_box(box['bbox'],*image.size,info['crop_ratio'])
  if tuple(coords)!=tuple(int(c[k]) for k in ['x1','y1','x2','y2']):raise ValueError('Crop coordinates changed')
  if c['class_name']!=('helmet' if box['class_id'] in (1,3) else 'no_helmet'):raise ValueError('Crop class changed')
  path=(prepared/c['crop']).resolve()
  if not path.is_relative_to(prepared) or sha256(path)!=c['crop_sha256']:raise ValueError('Head crop bytes changed')
 return {'status':'PASS','images':len(rows),'head_crops':len(crops),'fingerprint':info['fingerprint'],'summary':info['summary'],'checks':['source hashes','video and track isolation','duplicate image/pixel checks','prepared image and label bytes','fingerprint','crop coordinates/classes/hashes'],'annotation_quality':'Assistant visual draft; no independent human review.','model_training_performed':False}

def main():
 p=argparse.ArgumentParser();p.add_argument('--annotations',type=Path,default=Path('data/helmet_pilot/annotations.json'));p.add_argument('--manifest',type=Path,default=Path('data/helmet_pilot_export/manifest.csv'));p.add_argument('--data',type=Path,default=Path('data/tv2_prepared_pilot'));p.add_argument('--head-exclusions',type=Path,default=Path('data/helmet_pilot_export/head_exclusions.csv'));p.add_argument('--output',type=Path);a=p.parse_args();report=audit(a.annotations,a.manifest,a.data,a.head_exclusions)
 if a.output:write_json(a.output,report)
 print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
