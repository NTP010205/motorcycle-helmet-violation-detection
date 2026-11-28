"""Opt-in research adapter, not enabled in Streamlit by default.

Full-frame + 2x2 tiles, 25% overlap; class-aware NMS keeps conflicts visible.
All geometry stays in original pixel coordinates. No checkpoint/TV1 changes.
"""
import math


def tile_windows(width, height, overlap=.25):
    if width < 2 or height < 2 or not 0 <= overlap < 1:
        raise ValueError('Invalid dimensions/overlap')
    tw=min(width,math.ceil(width/(2-overlap)))
    th=min(height,math.ceil(height/(2-overlap)))
    return [(x,y,x+tw,y+th) for y in sorted({0,height-th}) for x in sorted({0,width-tw})]


def iou(a,b):
    ix=max(0,min(a['x2'],b['x2'])-max(a['x1'],b['x1']))
    iy=max(0,min(a['y2'],b['y2'])-max(a['y1'],b['y1']))
    intersection=ix*iy
    union=(a['x2']-a['x1'])*(a['y2']-a['y1'])+(b['x2']-b['x1'])*(b['y2']-b['y1'])-intersection
    return intersection/union if union>0 else 0.


def merge_predictions(predictions, threshold=.5):
    kept=[]
    for row in sorted(predictions,key=lambda x:-x['conf']):
        if any(row['label']==other['label'] and iou(row,other)>threshold for other in kept):
            continue
        kept.append(row.copy())
    return kept


class TiledDetector:
    def __init__(self,detector,overlap=.25,merge_iou=.5):
        self.detector=detector
        self.overlap=overlap
        self.merge_iou=merge_iou
        self.last_proposals=[]
        self.last_stats={}

    def detect(self,frame,conf=.25):
        height,width=frame.shape[:2]
        proposals=[dict(d,tile_source='full') for d in self.detector.detect(frame,conf)]
        windows=tile_windows(width,height,self.overlap)
        for index,(x1,y1,x2,y2) in enumerate(windows):
            for d in self.detector.detect(frame[y1:y2,x1:x2].copy(),conf):
                proposals.append(dict(d,x1=d['x1']+x1,x2=d['x2']+x1,
                                     y1=d['y1']+y1,y2=d['y2']+y1,tile_source=f'tile_{index}'))
        merged=merge_predictions(proposals,self.merge_iou)
        self.last_proposals=proposals
        self.last_stats={'windows':windows,'overlap':self.overlap,'merge_iou':self.merge_iou,
                         'before_merge':len(proposals),'after_merge':len(merged),
                         'suppressed':len(proposals)-len(merged),
                         'cross_class_overlap_pairs':sum(iou(a,b)>.5 and a['label']!=b['label'] for i,a in enumerate(merged) for b in merged[i+1:])}
        return [{k:d[k] for k in ['label','conf','x1','y1','x2','y2']} for d in merged]
