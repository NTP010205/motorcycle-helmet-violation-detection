from __future__ import annotations
import argparse,hashlib,json,math,shutil
from pathlib import Path
from PIL import Image
from src.tv2.common import NAMES,write_csv,write_json

def validate(annotation_file):
 path=Path(annotation_file).resolve();data=json.loads(path.read_text(encoding='utf-8'))
 if data.get('schema_version')!=1 or data.get('names')!=NAMES:raise ValueError('Wrong annotation schema/classes')
 groups,tracks,seen={}, {},set();accepted=[]
 for item in data['images']:
  ident=item['id'];split=item['split'];group=item['video']
  if not ident or ident in seen or Path(ident).name!=ident:raise ValueError('Duplicate/invalid image ID')
  seen.add(ident)
  if split not in ('train','val','test') or not group:raise ValueError('Invalid split/group')
  for mapping,key in [(groups,group),(tracks,item['track_id'])]:
   if key in mapping and mapping[key]!=split:raise ValueError('Source video/track leakage')
   mapping[key]=split
  if item.get('review_status') not in ('assistant_visual_review','human_reviewed'):continue
  image=(path.parent/item['image']).resolve()
  if not image.is_relative_to(path.parent):raise ValueError('Image path leaves dataset')
  if hashlib.sha256(image.read_bytes()).hexdigest()!=item['image_sha256']:raise ValueError('Image bytes changed')
  with Image.open(image) as im:w,h=im.size
  if [w,h]!=[item['width'],item['height']]:raise ValueError('Wrong image dimensions')
  boxes=item.get('boxes',[])
  if not any(b['class_id']==0 for b in boxes) or not any(b['class_id'] in (3,4) for b in boxes):raise ValueError('Accepted crop needs motorcycle and driver labels')
  for b in boxes:
   if type(b['class_id']) is not int or not 0<=b['class_id']<5 or len(b['bbox'])!=4:raise ValueError('Invalid box/class')
   if not all(isinstance(x,(int,float)) and math.isfinite(x) for x in b['bbox']):raise ValueError('Non-finite box')
   x1,y1,x2,y2=b['bbox']
   if not 0<=x1<x2<=w or not 0<=y1<y2<=h:raise ValueError('Box outside image')
  accepted.append((item,image))
 if {r['split'] for r,_ in accepted}!={'train','val','test'}:raise ValueError('Accepted annotations need all three splits')
 return data,accepted

def export(annotation_file,output):
 data,accepted=validate(annotation_file);output=Path(output).resolve()
 if output.exists() and any(output.iterdir()):raise FileExistsError('Choose a new output folder')
 (output/'images').mkdir(parents=True);(output/'labels').mkdir()
 manifest=[];excluded=[]
 for item,source in accepted:
  image=Path('images')/(item['id']+source.suffix.lower());label=Path('labels')/(item['id']+'.txt');shutil.copy2(source,output/image);lines=[];w,h=item['width'],item['height']
  for line,b in enumerate(item['boxes'],1):
   x1,y1,x2,y2=b['bbox'];coords=((x1+x2)/(2*w),(y1+y2)/(2*h),(x2-x1)/w,(y2-y1)/h)
   lines.append(str(b['class_id'])+' '+' '.join(f'{v:.9f}' for v in coords))
   if b['class_id'] and not b.get('head_usable',True):excluded.append({'image':image.as_posix(),'label_line':line,'reason':b.get('head_exclusion_reason','ambiguous_head_crop')})
  (output/label).write_text('\n'.join(lines)+'\n',encoding='utf-8');manifest.append({'image':image.as_posix(),'label':label.as_posix(),'group_id':item['video'],'split':item['split']})
 write_csv(output/'manifest.csv',manifest);write_csv(output/'head_exclusions.csv',excluded,['image','label_line','reason'])
 write_json(output/'provenance.json',{'source':data['source'],'annotation_origin':data['annotation_origin'],'limitations':data['limitations'],'accepted_images':len(accepted),'annotation_file_sha256':hashlib.sha256(Path(annotation_file).read_bytes()).hexdigest()})
 print('Exported',len(accepted),'real images; excluded head crops:',len(excluded));return manifest

def main():
 p=argparse.ArgumentParser();p.add_argument('--annotations',type=Path,default=Path('data/helmet_pilot/annotations.json'));p.add_argument('--output',type=Path,default=Path('data/helmet_pilot_export'));a=p.parse_args();export(a.annotations,a.output)
if __name__=='__main__':main()
