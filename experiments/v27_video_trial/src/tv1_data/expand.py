"""Download additional real candidate crops, WITHOUT manufacturing ground-truth boxes."""
import argparse,collections,csv,io,json,zipfile
from pathlib import Path
from src.tv1_data.source import source_metadata,get_index,collect
from src.tv2.common import write_json

LABELS=['DHelmet','DNoHelmet','DHelmetP1Helmet','DHelmetP1NoHelmet','DNoHelmetP1Helmet','DNoHelmetP1NoHelmet']
def expand(output,per_split=12,source_dir=Path('data/helmet_source'),exclude=Path('data/helmet_pilot/annotations.json'), selected_splits=('train','val','test')):
 catalog=source_metadata(source_dir);videos=set()
 for part in [1,3,5]:
  file=next(f for f in catalog['image_archives'] if f['name']==f'part_{part}.zip')
  videos.update(Path(e['name']).parent.name for e in get_index(file,source_dir/'index_cache'))
 used={r['video'] for r in json.loads(exclude.read_text())['images']}
 with (source_dir/'data_split.csv').open(newline='') as f:splits={r['video_id']:{'training':'train','validation':'val','test':'test'}[r['Set']] for r in csv.DictReader(f)}
 candidates=[]
 with zipfile.ZipFile(source_dir/'annotation.zip') as z:
  for video in sorted(videos-used):
   frames=collections.defaultdict(list)
   for raw in csv.DictReader(io.StringIO(z.read('annotation/'+video+'.csv').decode())):
    row={**raw,**{k:int(raw[k]) for k in ['frame_id','x','y','w','h']}};frames[row['frame_id']].append(row)
   best={}
   for rows in frames.values():
    for r in rows:
     x,y,w,h=[r[k] for k in ['x','y','w','h']]
     if r['label'] not in LABELS or min(w,h)<110 or h<160 or x<40 or y<40 or x+w>1880 or y+h>1040:continue
     crop=[x-15,y-15,x+w+15,y+h+15]
     if any(o['track_id']!=r['track_id'] and min(crop[2],o['x']+o['w'])>max(crop[0],o['x']) and min(crop[3],o['y']+o['h'])>max(crop[1],o['y']) for o in rows):continue
     if w*h>best.get(r['label'],{}).get('score',0):best[r['label']]={'video':video,'frame':r['frame_id'],'label':r['label'],'score':w*h,'split':splits[video]}
   candidates.extend(best.values())
 selected=[]
 for split in selected_splits:
  for n in range(per_split):
   desired=LABELS[n%len(LABELS)];valid=[r for r in candidates if r['split']==split and r['video'] not in used]
   if not valid:break
   valid.sort(key=lambda r:(r['label']!=desired,-r['score']));r=valid[0];used.add(r['video']);selected.append({'id':f'{100+len(selected):03d}_{r["video"]}_f{r["frame"]}','video':r['video'],'frame':r['frame'],'label':r['label'],'boxes':[],'exclude_heads':[]})
 recipe=Path(output).parent/(Path(output).name+'_recipe.json');write_json(recipe,selected)
 collect(output,source_dir,recipe)
 print('Extra crops are PENDING_REVIEW, not training-ready. Build review HTML, draw boxes, then export.')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=Path('data/helmet_extra'));p.add_argument('--per-split',type=int,default=12);p.add_argument('--exclude',type=Path,default=Path('data/helmet_pilot/annotations.json'));p.add_argument('--splits', nargs='+', choices=['train','val','test'], default=['train','val']);a=p.parse_args()
 if not 1<=a.per_split<=300:p.error('per-split must be 1..300')
 expand(a.output,a.per_split,exclude=a.exclude,selected_splits=a.splits)
