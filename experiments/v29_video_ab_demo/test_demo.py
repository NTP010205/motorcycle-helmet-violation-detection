from pathlib import Path
from io import BytesIO
import json
import av,numpy as np,pytest,torch
from PIL import Image
from ultralytics.engine.results import Results
from runtime import (
    ROOT,
    MODEL_PATHS,
    MODEL_HASHES,
    SELECTABLE_MODELS,
    COMPARE_MODELS,
    DEFAULT_MODEL,
    GeometryAdapter,
    Backend,
    backend,
    format_model_label,
)
from engine import process_video,digest,overlay
import image_demo

def test_class_palette_matches_raw_tracking_final_and_preserves_input():
 from palette import CLASS_RGB,class_bgr
 assert len(set(CLASS_RGB.values()))==5
 for name in CLASS_RGB:
  image=np.zeros((200,400,3),np.uint8)
  d=dict(label=name,conf=.8,x1=40,y1=50,x2=120,y2=120)
  row=dict(track_id='H1',raw_class=name,conf=.8,bbox=[40,50,120,120],pool='H',evidence_kind='DETECTION',decision='REVIEW',helmet_state='UNKNOWN',role_state='UNKNOWN')
  for mode in ['raw','tracking','final']:
   rendered=overlay(image,'V25',mode,1,0,[d],[row],True)
   assert tuple(rendered[90,40])==class_bgr(name)
  assert not image.any()

def test_id_is_separate_from_confidence_and_role():
 from engine import detection_text,track_text
 assert detection_text(dict(label='rider_helmet',conf=.46))=='rider_helmet conf=0.46'
 r=dict(track_id='H46',raw_class='rider_helmet',conf=.37,evidence_kind='DETECTION',pool='H',decision='REVIEW')
 assert 'ID:H46' in track_text(r,'tracking') and 'conf=0.37' in track_text(r,'tracking')
 r['raw_class']='pillion_helmet'
 assert 'pillion_helmet' in track_text(r,'tracking') # never freeze a role for a stable-looking display
 r.update(evidence_kind='TRACK_MEMORY',conf=None)
 assert 'no new detection' in track_text(r,'final') and 'conf=' not in track_text(r,'final')

def test_registry_and_default():
 assert DEFAULT_MODEL=='V25'
 assert SELECTABLE_MODELS==('V25','EXP2','EXP3','PILOT_C')
 assert COMPARE_MODELS==('V25','EXP2','EXP3')
 assert tuple(MODEL_PATHS)==SELECTABLE_MODELS
 assert MODEL_PATHS['PILOT_C']==ROOT/'release/exp4_pilot_c_final/weights/best.pt'
 assert MODEL_HASHES['PILOT_C']=='403e8e47b81e7cf3937834cbdd1f654cda943f86ab9e0b8d19d558427c527378'
 assert format_model_label('V25')=='V25 — Mặc định'
 assert format_model_label('PILOT_C')=='PILOT_C — EXP4 Final Research'
 for key,path in MODEL_PATHS.items():assert digest(path)==MODEL_HASHES[key]

def test_missing_or_corrupt_pilot_c_refuses_fallback(tmp_path,monkeypatch):
 buf=BytesIO();Image.new('RGB',(64,64),(10,20,30)).save(buf,format='PNG');img_bytes=buf.getvalue()
 missing=tmp_path/'missing_best.pt'
 monkeypatch.setitem(MODEL_PATHS,'PILOT_C',missing)
 image_demo.image_detector.clear()
 try:
  with pytest.raises(backend.BackendUnavailable,match='No fallback to V25'):
   backend.verify_checkpoint('PILOT_C')
  with pytest.raises(backend.BackendUnavailable,match='No fallback to V25'):
   image_demo.detect_image(img_bytes,'PILOT_C','cpu')
  with pytest.raises(backend.BackendUnavailable):
   Backend('PILOT_C',640,'cpu')
  corrupt=tmp_path/'corrupt_best.pt';corrupt.write_bytes(b'corrupt-bytes')
  monkeypatch.setitem(MODEL_PATHS,'PILOT_C',corrupt)
  with pytest.raises(backend.BackendUnavailable,match='Checkpoint checksum mismatch'):
   backend.verify_checkpoint('PILOT_C')
 finally:
  image_demo.image_detector.clear()

def test_zero_area_preserved_but_cannot_crash_tv1():
 frame=np.zeros((100,100,3),np.uint8)
 data=torch.tensor([[0,1,0,20,.8,0],[1,2,3,4,.9,3],[5,5,95,95,.7,0]])
 original=Results(frame,'test',dict(enumerate(['motorcycle','pillion_helmet','pillion_no_helmet','rider_helmet','rider_no_helmet'])),boxes=data)
 class Model:
  def predict(self,**kw):return [original]
 adapter=GeometryAdapter(Model());safe=adapter.predict(source=frame)
 assert len(adapter.raw_boxes)==3 and len(adapter.invalid_boxes)==1
 assert len(original.boxes)==3 and len(safe[0].boxes)==2
 assert torch.equal(safe[0].boxes.data,data[1:]) # retain tiny real head and large motorcycle unchanged

class EmptyBackend:
 def __init__(self,*args):
  from types import SimpleNamespace
  self._pipeline=SimpleNamespace(detector=SimpleNamespace(last_seconds=0))
 def analyze(self,frame,**kwargs):
  return dict(tv1_raw_detections=[],bikes=[],unassigned_riders=[],recovered_unassigned_people=[])

def test_real_video_timestamps_and_skipped_frames(tmp_path):
 source=next((ROOT/'reports/video').glob('*.mp4'))
 result=process_video(source,tmp_path/'run',models=('V25','EXP3','PILOT_C'),stride=2,limit=6,backend_factory=EmptyBackend)
 assert result['frames_decoded']==6 and result['frames_analyzed']==3
 assert len(result['videos'])==9 and all(x['timestamps_verified'] for x in result['videos'])
 assert result['models']['PILOT_C']['sha256']==MODEL_HASHES['PILOT_C']
 rows=[json.loads(x) for x in (tmp_path/'run/PILOT_C_FRAMES.jsonl').read_text().splitlines()]
 assert [r['frame_index'] for r in rows if r['analyzed']]==[1,3,5]
 assert all(not r['raw_yolo'] and not r['final'] for r in rows if not r['analyzed'])
 assert all(r['final']==[] for r in rows) # no detections never invents a rider
 with pytest.raises(FileExistsError):process_video(source,tmp_path/'run')

def test_not_analyzed_has_no_boxes():
 frame=np.full((160,320,3),100,np.uint8)
 raw=[dict(label='rider_helmet',conf=.9,x1=40,y1=40,x2=80,y2=80)]
 rendered=overlay(frame,'V25','raw',2,.04,raw,[],False)
 assert np.array_equal(rendered[:-28],frame[:-28])

def test_streamlit_controls_and_saved_video():
 from streamlit.testing.v1 import AppTest
 app=AppTest.from_file(str(Path(__file__).with_name('app.py')),default_timeout=15).run()
 assert not app.exception
 assert app.sidebar.selectbox[0].value=='V25'
 assert list(app.sidebar.selectbox[0].options)==[format_model_label(k) for k in SELECTABLE_MODELS]
 app.sidebar.selectbox[0].select(format_model_label('PILOT_C')).run()
 assert not app.exception and app.sidebar.selectbox[0].value=='PILOT_C'
 assert any('PILOT_C — EXP4 Final Research' in el.value for el in app.sidebar.info)
 for key in ('EXP2','EXP3','V25'):
  app.sidebar.selectbox[0].select(format_model_label(key)).run()
  assert not app.exception and app.sidebar.selectbox[0].value==key
 app.radio[0].set_value('Video phát triển có sẵn').run()
 assert not app.exception

