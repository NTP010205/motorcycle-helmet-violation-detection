import numpy as np
from src.app.tiled_inference import tile_windows,merge_predictions,TiledDetector

def box(label='motorcycle',confidence=.8):
    return dict(label=label,conf=confidence,x1=1.,y1=2.,x2=10.,y2=12.)

def test_tiles_cover_source_with_overlap():
    windows=tile_windows(100,80)
    mask=np.zeros((80,100),dtype=int)
    for x,y,x2,y2 in windows:mask[y:y2,x:x2]+=1
    assert mask.min()==1 and mask.max()==4 and len(windows)==4
    assert abs((windows[0][2]-windows[1][0])/windows[0][2]-.25)<.03

def test_nms_same_class_only():
    result=merge_predictions([box(),box(confidence=.6),box('rider_helmet')])
    assert len(result)==2 and result[0]['conf']==.8

def test_coordinates_and_contract():
    class Detector:
        def detect(self,frame,conf=.25):return [box()]
    model=TiledDetector(Detector())
    result=model.detect(np.zeros((80,100,3),np.uint8))
    assert len(result)==4
    assert any(d['x1']==43. and d['y1']==36. for d in result)
    assert all(set(d)==set(box()) for d in result)
    assert model.last_stats['suppressed']==1

def test_empty_predictions():
    class Detector:
        def detect(self,frame,conf=.25):return []
    assert TiledDetector(Detector()).detect(np.zeros((80,100,3),np.uint8))==[]
