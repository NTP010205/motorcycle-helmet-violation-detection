from __future__ import annotations
import argparse,collections,csv,hashlib,io,json,struct,time,urllib.request,urllib.error,zipfile,zlib
from pathlib import Path
from PIL import Image
from src.tv2.common import NAMES,write_json

SOURCE={'name':'HELMET Dataset','url':'https://osf.io/4pwj8/','doi':'10.1109/ACCESS.2020.3021357','license':'CC BY 4.0','license_url':'https://creativecommons.org/licenses/by/4.0/','authors':['Hanhe Lin','Jeremiah D. Deng','Deike Albers','Felix Wilhelm Siebert']}
META={'annotation.zip':('https://osf.io/download/buh57/','6b7f2245dc09e6da3bbe1699c0ce87e4777f32080570b967f4f93c894af9e55c'),'data_split.csv':('https://osf.io/download/q7rmb/','d9cdaa6a03c5b34d68f6c500554b0f6b4ef939015f1cfff8aeeff6d98fcfe8f7'),'Readme.txt':('https://osf.io/download/pvecy/','7dd7e33d4f4954590c348b7fd528ee0ab511b4c382045be9fe9313d77669d9c8')}
class RangeFile(io.RawIOBase):
 def __init__(self,url,size):self.source_url=self.url=url;self.size=size;self.pos=0
 def seekable(self):return True
 def readable(self):return True
 def tell(self):return self.pos
 def seek(self,offset,whence=0):
  self.pos=offset if whence==0 else self.pos+offset if whence==1 else self.size+offset
  if self.pos<0:raise ValueError('Negative ZIP offset')
  return self.pos
 def read(self,n=-1):
  n=min(self.size-self.pos,n if n>=0 else self.size-self.pos)
  if n<=0:return b''
  if n>20_000_000:raise ValueError('Refusing a range larger than 20 MB')
  start=self.pos;end=start+n-1
  for attempt in range(3):
   try:
    request=urllib.request.Request(self.url,headers={'Range':f'bytes={start}-{end}','Accept-Encoding':'identity'})
    with urllib.request.urlopen(request,timeout=60) as r:
     if r.status!=206 or r.headers.get('Content-Range')!=f'bytes {start}-{end}/{self.size}':raise ValueError('Server did not honor the exact byte range; no full ZIP downloaded')
     data=r.read(n+1);self.url=r.url
    if len(data)!=n:raise ValueError('Truncated range')
    self.pos+=n;return data
   except (urllib.error.URLError,TimeoutError):
    self.url=self.source_url
    if attempt==2:raise
    time.sleep(attempt+1)

def get_index(file,cache):
 path=Path(cache)/(file['name']+'.index.json')
 if path.is_file():return json.loads(path.read_text())
 reader=RangeFile(file['download'],file['size'])
 with zipfile.ZipFile(reader) as archive:
  entries=[{'name':z.filename,'size':z.file_size,'compressed':z.compress_size,'offset':z.header_offset,'crc':z.CRC,'method':z.compress_type} for z in archive.infolist() if z.filename.endswith('.jpg')]
 write_json(path,entries);return entries

def fetch_entry(file,entry):
 reader=RangeFile(file['download'],file['size']);reader.seek(entry['offset']);data=reader.read(entry['compressed']+512)
 if data[:4]!=b'PK\x03\x04':raise ValueError('Invalid ZIP local header')
 n,e=struct.unpack_from('<HH',data,26);start=30+n+e;end=start+entry['compressed']
 if end>len(data):data+=reader.read(end-len(data))
 payload=data[start:end]
 if entry['method']==8:raw=zlib.decompress(payload,-15)
 elif entry['method']==0:raw=payload
 else:raise ValueError('Unsupported ZIP compression')
 if len(raw)!=entry['size'] or zlib.crc32(raw)!=entry['crc']:raise ValueError('ZIP entry checksum mismatch')
 return raw

def source_metadata(root):
 root=Path(root);root.mkdir(parents=True,exist_ok=True)
 for name,(url,expected) in META.items():
  path=root/name
  if not path.exists():
   with urllib.request.urlopen(url,timeout=60) as response:data=response.read(10_000_001)
   if len(data)>10_000_000:raise ValueError('Metadata too large')
   if hashlib.sha256(data).hexdigest()!=expected:raise ValueError('Source metadata checksum changed: '+name)
   path.write_bytes(data)
  if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:raise ValueError('Corrupt source metadata: '+name)
 catalog=root/'source_catalog.json'
 if not catalog.exists():
  url='https://api.osf.io/v2/nodes/4pwj8/files/osfstorage/5e68b6a10cd06c008f000c45/?page[size]=100'
  d=json.load(urllib.request.urlopen(url,timeout=60));files=[]
  for x in d['data']:
   a=x['attributes'];files.append({'name':a['name'],'size':a['size'],'sha256':a['extra']['hashes']['sha256'],'download':x['links']['download']})
  write_json(catalog,{'source':SOURCE,'retrieved_on':'2026-10-24','image_archives':files})
 return json.loads(catalog.read_text())

def collect(output,source_dir,recipe):
 from concurrent.futures import ThreadPoolExecutor,as_completed
 output,source_dir=Path(output),Path(source_dir)
 if (output/'annotations.json').exists():raise FileExistsError('Annotations already exist; use a new output folder to preserve review edits')
 catalog=source_metadata(source_dir)
 recipes=json.loads(Path(recipe).read_text());index={}
 def load_index(part):
  file=next(f for f in catalog['image_archives'] if f['name']==f'part_{part}.zip')
  return file,get_index(file,source_dir/'index_cache')
 with ThreadPoolExecutor(3) as pool:
  for file,entries in pool.map(load_index,[1,3,5]):
   for entry in entries:index[(Path(entry['name']).parent.name,int(Path(entry['name']).stem))]=(file,entry)
 with (source_dir/'data_split.csv').open(newline='') as f:splits={r['video_id']:{'training':'train','validation':'val','test':'test'}[r['Set']] for r in csv.DictReader(f)}
 z=zipfile.ZipFile(source_dir/'annotation.zip');(output/'images').mkdir(parents=True,exist_ok=True);(output/'records').mkdir(exist_ok=True)
 def one(recipe):
  ident=recipe['id'];record_path=output/'records'/(ident+'.json')
  if record_path.exists():return json.loads(record_path.read_text())
  video,frame,label=recipe['video'],recipe['frame'],recipe['label']
  rows=list(csv.DictReader(io.StringIO(z.read('annotation/'+video+'.csv').decode('utf-8-sig'))))
  rows=[{**r, **{k:int(r[k]) for k in ['frame_id','x','y','w','h']}} for r in rows if int(r['frame_id'])==frame]
  valid=[]
  for r in rows:
   x,y,w,h=[r[k] for k in ['x','y','w','h']]
   if r['label']!=label or min(w,h)<110 or h<160 or x<40 or y<40 or x+w>1880 or y+h>1040:continue
   if int(ident.split('_')[0])<59 and (w>=650 or h>=700):continue
   crop=[x-15,y-15,x+w+15,y+h+15]
   if any(o['track_id']!=r['track_id'] and min(crop[2],o['x']+o['w'])>max(crop[0],o['x']) and min(crop[3],o['y']+o['h'])>max(crop[1],o['y']) for o in rows):continue
   valid.append(r)
  if not valid:raise ValueError('Source annotation no longer matches the reviewed recipe')
  row=max(valid,key=lambda r:r['w']*r['h']);x,y,w,h=[row[k] for k in ['x','y','w','h']];crop=[x-15,y-15,x+w+15,y+h+15]
  file,entry=index[(video,frame)];raw=fetch_entry(file,entry)
  with Image.open(io.BytesIO(raw)) as im:im=im.crop(crop).convert('RGB')
  relative=Path('images')/(ident+'.png');im.save(output/relative)
  record={'id':ident,'video':video,'frame_id':frame,'track_id':row['track_id'],'label':label,'split':splits[video],'crop':crop,'width':im.width,'height':im.height,'image':relative.as_posix(),'image_sha256':hashlib.sha256((output/relative).read_bytes()).hexdigest(),'frame_sha256':hashlib.sha256(raw).hexdigest(),'archive_entry':entry['name'],'archive_download':file['download'],'entry_crc32':entry['crc'],'review_status':'assistant_visual_review' if recipe['boxes'] else 'pending_review','review_note':('Approximate visible-object boxes drawn by assistant after viewing original images and coordinate grids. No independent human review.' if recipe['boxes'] else 'Unlabeled source crop. Draw all visible objects and review before exporting.'),'boxes':[]}
  classes=[0,4 if label.startswith('DNoHelmet') else 3]
  if 'P1' in label:classes.append(2 if 'P1NoHelmet' in label else 1)
  for line,(cid,box) in enumerate(zip(classes,recipe['boxes']),1):
   b={'class_id':cid,'bbox':[round(box[0]*im.width/100),round(box[1]*im.height/100),round(box[2]*im.width/100),round(box[3]*im.height/100)],'head_usable':line not in recipe.get('exclude_heads',[])}
   if not b['head_usable']:b['head_exclusion_reason']='another_head_with_different_state_or_ambiguous_crop'
   record['boxes'].append(b)
  if recipe['boxes'] and len(record['boxes'])!=len(classes):raise ValueError('Recipe label/box mismatch')
  write_json(record_path,record);print('OK',ident,flush=True);return record
 records=[]
 with ThreadPoolExecutor(6) as pool:
  futures=[pool.submit(one,r) for r in recipes]
  for f in as_completed(futures):records.append(f.result())
 records.sort(key=lambda r:r['id'])
 data={'schema_version':1,'names':NAMES,'source':SOURCE,'annotation_origin':'Assistant visual draft labels, cross-checked with source helmet attributes. New person and physical motorcycle boxes are not original HELMET ground truth.','limitations':['Selected track crops, not the complete dataset or full traffic scenes.','Official video-level split; camera sites may overlap.','No independent human annotation review.','Original TV1 training images unavailable; overlap with the old checkpoint is unknown. Retrain both detectors on this split.'],'images':records}
 write_json(output/'annotations.json',data);print('COMPLETE',collections.Counter(r['split'] for r in records),flush=True)

def main():
 p=argparse.ArgumentParser(description='Re-download the visually annotated HELMET pilot from original public sources.')
 p.add_argument('--output',type=Path,default=Path('data/helmet_pilot'));p.add_argument('--source',type=Path,default=Path('data/helmet_source'));p.add_argument('--recipe',type=Path,default=Path('data/helmet_pilot_recipe.json'))
 a=p.parse_args();collect(a.output,a.source,a.recipe)
if __name__=='__main__':main()
