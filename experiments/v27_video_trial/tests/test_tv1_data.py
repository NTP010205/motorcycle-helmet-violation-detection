import io,json,zipfile
from pathlib import Path
import numpy as np
import pytest
from PIL import Image
from src.tv1_data import source
from src.tv1_data.audit import audit
from src.tv1_data.export import validate,export
from src.tv2.common import NAMES,sha256
from src.tv2.data import prepare

def fixture(tmp_path):
 rows=[]
 for i,s in enumerate(['train','val','test']):
  p=tmp_path/(s+'.png');Image.fromarray(np.random.default_rng(i).integers(0,256,(120,120,3),dtype=np.uint8)).save(p)
  rows.append({'id':s,'image':p.name,'image_sha256':sha256(p),'width':120,'height':120,'video':'video_'+s,'track_id':'track_'+s,'split':s,'review_status':'assistant_visual_review','boxes':[{'class_id':0,'bbox':[0,40,120,120]},{'class_id':3,'bbox':[40,0,110,110],'head_usable':True},{'class_id':2,'bbox':[0,0,60,100],'head_usable':False}]})
 d={'schema_version':1,'names':NAMES,'source':{'name':'unit test only'},'annotation_origin':'synthetic fixture; not real training data','limitations':[],'images':rows};p=tmp_path/'annotations.json';p.write_text(json.dumps(d));return p,d

def test_export_excludes_only_head_and_audit_detects_tamper(tmp_path):
 p,d=fixture(tmp_path);out=tmp_path/'export';prepared=tmp_path/'prepared';export(p,out);info=prepare(out/'manifest.csv',prepared,head_exclusions=out/'head_exclusions.csv')
 assert len(info['records'][0]['boxes'])==3
 assert info['summary']['train']['head_classes']=={'helmet':1}
 assert audit(p,out/'manifest.csv',prepared,out/'head_exclusions.csv')['status']=='PASS'
 crop=next((prepared/'head_cls').rglob('*.jpg'));crop.write_bytes(crop.read_bytes()+b'changed')
 with pytest.raises(ValueError,match='Head crop'):audit(p,out/'manifest.csv',prepared,out/'head_exclusions.csv')

@pytest.mark.parametrize('kind',['track','video','nan','tamper','path'])
def test_review_errors_rejected(tmp_path,kind):
 p,d=fixture(tmp_path)
 if kind=='track':d['images'][1]['track_id']=d['images'][0]['track_id']
 elif kind=='video':d['images'][1]['video']=d['images'][0]['video']
 elif kind=='nan':d['images'][0]['boxes'][1]['bbox'][0]=float('nan')
 elif kind=='tamper':(tmp_path/'train.png').write_bytes(b'bad')
 else:d['images'][0]['image']='../escape.png'
 p.write_text(json.dumps(d))
 with pytest.raises(ValueError):validate(p)

def test_no_automatic_ground_truth_from_metadata(tmp_path):
 p,d=fixture(tmp_path);d['images'][0].update(review_status='pending_review',boxes=[],label='DHelmetP1NoHelmet');p.write_text(json.dumps(d))
 with pytest.raises(ValueError,match='all three splits'):export(p,tmp_path/'export')
 assert not (tmp_path/'export').exists()

def test_server_full_archive_is_not_read(monkeypatch):
 class Response:
  status=200;headers={}
  def __enter__(self):return self
  def __exit__(self,*a):pass
  def read(self,*a):raise AssertionError('Must not download entire ZIP')
 monkeypatch.setattr(source.urllib.request,'urlopen',lambda *a,**kw:Response())
 with pytest.raises(ValueError,match='exact byte range'):source.RangeFile('https://osf.io/example/',5000000000).read(100)

def test_zip_crc(monkeypatch):
 f=io.BytesIO()
 with zipfile.ZipFile(f,'w',compression=zipfile.ZIP_DEFLATED) as z:z.writestr('frame.jpg',b'unit test payload')
 raw=f.getvalue()
 with zipfile.ZipFile(io.BytesIO(raw)) as z:
  e=z.infolist()[0];entry={'name':e.filename,'size':e.file_size,'compressed':e.compress_size,'offset':e.header_offset,'crc':e.CRC,'method':e.compress_type}
 monkeypatch.setattr(source,'RangeFile',lambda *a:io.BytesIO(raw));file={'download':'https://osf.io/example/','size':len(raw)}
 assert source.fetch_entry(file,entry)==b'unit test payload'
 entry['crc']^=1
 with pytest.raises(ValueError,match='checksum'):source.fetch_entry(file,entry)

def test_real_pilot_all_classes_and_splits():
 root=Path(__file__).resolve().parents[1];report=audit(root/'data/helmet_pilot/annotations.json',root/'data/helmet_pilot_export/manifest.csv',root/'data/tv2_prepared_pilot',root/'data/helmet_pilot_export/head_exclusions.csv')
 assert report['status']=='PASS'
 assert all(report['summary'][s]['detection_classes'].get(c,0)>0 for s in ['train','val','test'] for c in NAMES)
 assert all(report['summary'][s]['head_classes'].get(c,0)>0 for s in ['train','val','test'] for c in ['helmet','no_helmet'])
