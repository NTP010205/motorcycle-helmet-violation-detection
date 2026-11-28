"""Process-local model registry; reuse existing TV1/TV2/TV3 and tracking code."""
from pathlib import Path
import sys,time

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'experiments/v27_video_trial'
sys.path.insert(0,str(BASE))
import backend_adapter as backend

MODEL_PATHS={
 'V25':ROOT/'runs/v25_yolov8m_trial/train/weights/best.pt',
 'EXP2':ROOT/'runs/v29_mix_exp2/V29-MIX-EXP2/weights/last.pt',
 'EXP3':ROOT/'runs/v29_mix_exp3/V29-MIX-EXP3/weights/last.pt',
 'PILOT_C':ROOT/'release/exp4_pilot_c_final/weights/best.pt',
}
MODEL_HASHES={
 'V25':'be11674c079341284e3299fee1a01e97122dfbee3fc745f6c92da67d8aa3bfe6',
 'EXP2':'d6682b3c5435256481aa0254585b6e08b09444c6350557413f0327b3a6f71fe4',
 'EXP3':'1f2c320d26b7b3e285d1926dd55b64c8ad4b13f8993e9fc1bf93e1aee83b892b',
 'PILOT_C':'403e8e47b81e7cf3937834cbdd1f654cda943f86ab9e0b8d19d558427c527378',
}
DEFAULT_MODEL='V25'
SELECTABLE_MODELS=tuple(MODEL_PATHS)
COMPARE_MODELS=('V25','EXP2','EXP3')
MODEL_LABELS={
 'V25':'V25 — Mặc định',
 'EXP2':'EXP2',
 'EXP3':'EXP3',
 'PILOT_C':'PILOT_C — EXP4 Final Research',
}
def format_model_label(key):
 return MODEL_LABELS.get(key,key)
def model_path(key):
 if key not in MODEL_PATHS:raise ValueError(f'Unknown demo model: {key}')
 return MODEL_PATHS[key]

# Overrides are limited to this separately launched Python process. No baseline file edits.
backend.MODEL_HASHES=MODEL_HASHES
backend.model_path=model_path
backend.RUNTIME_ROOT=ROOT/'reports/v29_video_ab_demo/runtime'
backend.INFERENCE_OPTIONS.update(rect=False,verbose=False,save=False)

class GeometryAdapter(backend.FixedInferenceModel):
 """Preserve all raw boxes, quarantine only boxes with no drawable area.

 No size/position/class heuristic is applied to positive-area detections.
 TV1's unchanged API otherwise raises on a zero-area prediction and stops video.
 """
 def __init__(self,model):
  super().__init__(model);self.raw_boxes=[];self.invalid_boxes=[]
 def predict(self,**kwargs):
  import copy,torch
  results=super().predict(**kwargs);self.raw_boxes=[];self.invalid_boxes=[];safe=[]
  for result in results:
   boxes=result.boxes
   if boxes is None:safe.append(result);continue
   if not torch.isfinite(boxes.data).all():raise ValueError('Non-finite raw prediction; refuse invalid inference')
   valid=(boxes.xyxy[:,2]>boxes.xyxy[:,0]) & (boxes.xyxy[:,3]>boxes.xyxy[:,1])
   for i,(xy,c,conf) in enumerate(zip(boxes.xyxy.tolist(),boxes.cls.tolist(),boxes.conf.tolist())):
    row={'class_id':int(c),'label':backend.CLASS_NAMES[int(c)],'conf':float(conf),'xyxy':xy}
    self.raw_boxes.append(row)
    if not bool(valid[i]):self.invalid_boxes.append({**row,'reason':'ZERO_OR_NEGATIVE_AREA_RAW_OUTPUT_NOT_RENDERABLE'})
   clone=copy.copy(result);clone.boxes=boxes[valid];safe.append(clone)
  return safe

backend.FixedInferenceModel=GeometryAdapter

class Backend(backend.Backend):
 def __init__(self,model_key=DEFAULT_MODEL,imgsz=640,device='cpu'):
  if imgsz!=640:raise ValueError('This demo uses fixed imgsz=640')
  super().__init__(model_key,imgsz,device)
  detector=self._pipeline.detector
  original=detector.detect
  def timed_detect(frame,conf=.25):
   import torch
   cuda=str(device)!='cpu' and torch.cuda.is_available()
   if cuda:torch.cuda.synchronize()
   start=time.perf_counter()
   result=original(frame,conf)
   if cuda:torch.cuda.synchronize()
   detector.last_seconds=time.perf_counter()-start
   return result
  detector.detect=timed_detect

 def analyze(self,frame,frame_index=1,fps=1.0,conf=.25):
  with self._lock:
   result=super().analyze(frame,frame_index,fps,conf)
   adapter=self._pipeline.detector.detector._model
   result['ultralytics_raw_boxes']=adapter.raw_boxes
   result['invalid_geometry_predictions']=adapter.invalid_boxes
   result['experimental_model'].update(rect=False,half=False)
   return result

