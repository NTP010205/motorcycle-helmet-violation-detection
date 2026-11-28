"""Streaming, single-decode video inference and timestamp-preserving MP4 export."""
from __future__ import annotations
from pathlib import Path
from fractions import Fraction
from collections import Counter
import csv,hashlib,json,time,os
import av,cv2,numpy as np
from runtime import Backend,MODEL_HASHES,SELECTABLE_MODELS
from src.video_trial.tracking import VideoTracking
from palette import class_bgr

FIELDS=['model','frame_index','timestamp_s','analyzed','track_id','pool','evidence_kind','source','class','confidence','helmet','role','bike_track_id','decision','review_reasons','bbox','id_status']
def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def dump(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def serial(x):
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,np.ndarray):return x.tolist()
    raise TypeError(type(x).__name__)

def info(path):
    with av.open(str(path)) as c:
        if not c.streams.video:raise ValueError('No decodable video stream')
        s=c.streams.video[0]
        if not s.average_rate or s.average_rate<=0:raise ValueError('Invalid FPS')
        if s.width%2 or s.height%2:raise ValueError('H.264 yuv420p needs even dimensions; no automatic crop/resize')
        if (s.sample_aspect_ratio or 1)!=1 or s.metadata.get('rotate','0') not in {'','0'}:raise ValueError('Rotation/non-square pixels need explicit geometry review')
        return dict(width=s.width,height=s.height,fps=str(s.average_rate),time_base=str(s.time_base),declared_frames=s.frames,duration_seconds=float(c.duration/av.time_base) if c.duration else None,codec=s.codec_context.name,audio_omitted=bool(c.streams.audio))

def detection_text(d):
    return f"{d['label']} conf={d['conf']:.2f}"

def track_text(r,mode):
    memory=r['evidence_kind']!='DETECTION'
    label=f"ID:{r['track_id']}" if r['track_id'] else 'ID:PENDING'
    text=f"{label} | {r['raw_class']}"
    if memory:
        return text+' | TRACK_MEMORY UNKNOWN/REVIEW (no new detection)'
    text+=f" conf={r['conf']:.2f}"
    if mode=='final':
        if r['pool']!='B':text+=' | '+r.get('helmet_state','UNKNOWN')+'/'+r.get('role_state','UNKNOWN')
        if r.get('decision')=='REVIEW':text+=' REVIEW'
    return text

def overlay(frame,tag,mode,index,timestamp,raw,rows,analyzed=True):
    im=frame.copy()
    if analyzed:
        if mode=='raw':
            items=[dict(bbox=[d[k] for k in ['x1','y1','x2','y2']],text=detection_text(d),color=class_bgr(d['label']),memory=False) for d in raw]
        else:
            items=[]
            for r in rows:
                memory=r['evidence_kind']!='DETECTION';color=class_bgr(r['raw_class'])
                text=track_text(r,mode)
                items.append(dict(bbox=r['bbox'],text=text,color=color,memory=memory))
        for item in items:
            x1,y1,x2,y2=map(round,item['bbox']);x1=max(0,min(im.shape[1]-1,x1));x2=max(0,min(im.shape[1]-1,x2));y1=max(0,min(im.shape[0]-1,y1));y2=max(0,min(im.shape[0]-1,y2))
            if item['memory']:
                for x in range(x1,x2,16):cv2.line(im,(x,y1),(min(x+8,x2),y1),item['color'],2);cv2.line(im,(x,y2),(min(x+8,x2),y2),item['color'],2)
            else:cv2.rectangle(im,(x1,y1),(x2,y2),item['color'],2)
            cv2.putText(im,item['text'],(x1,max(14,y1-5)),cv2.FONT_HERSHEY_SIMPLEX,.43,item['color'],1,cv2.LINE_AA)
    footer=f'EXPERIMENTAL {tag} | {mode.upper()} | f{index} t={timestamp:.3f}s | '+('NOT VERIFIED - TRACK IDs PROVISIONAL' if analyzed else 'NOT ANALYZED - NO DETECTIONS OR TRACK BOXES SHOWN')
    cv2.rectangle(im,(0,im.shape[0]-28),(im.shape[1],im.shape[0]),(0,0,0),-1)
    cv2.putText(im,footer,(6,im.shape[0]-9),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1,cv2.LINE_AA)
    return im

class Writer:
    def __init__(self,path,meta):
        self.path=path;self.tmp=path.with_suffix('.partial.mp4');self.container=av.open(str(self.tmp),'w',format='mp4',options={'movflags':'+faststart'})
        self.stream=self.container.add_stream('libx264',rate=Fraction(meta['fps']));self.stream.width=meta['width'];self.stream.height=meta['height'];self.stream.pix_fmt='yuv420p';self.stream.time_base=Fraction(meta['time_base']);self.stream.codec_context.time_base=self.stream.time_base
        self.stream.options={'crf':'20','preset':'ultrafast','bf':'0','threads':'2'};self.durations={}
    def mux(self,p):
        moment=p.pts*p.time_base;duration=self.durations.pop(moment,None)
        if duration is not None and duration>0:p.duration=int(duration/p.time_base)
        self.container.mux(p)
    def frame(self,bgr,pts,timebase,duration):
        f=av.VideoFrame.from_ndarray(bgr,format='bgr24');f.pts=pts;f.time_base=timebase;self.durations[pts*timebase]=duration
        for p in self.stream.encode(f):self.mux(p)
    def close(self):
        for p in self.stream.encode():self.mux(p)
        self.container.close()
    def verify(self,meta,timeline):
        count=0
        with av.open(str(self.tmp)) as c, timeline.open(encoding='utf-8') as log:
            s=c.streams.video[0];assert (s.width,s.height)==(meta['width'],meta['height'])
            for f in c.decode(video=0):
                line=log.readline();assert line,'Extra output frame';r=json.loads(line)
                assert abs(f.pts*f.time_base-Fraction(r['relative_pts']))<=Fraction(meta['time_base'])
                count+=1
            assert not log.readline(),'Missing output frames'
            duration=float(s.duration*s.time_base) if s.duration is not None else None;fps=str(s.average_rate)
        self.tmp.replace(self.path)
        return dict(file=self.path.name,frames=count,timestamps_verified=True,geometry_verified=True,fps=fps,duration_s=duration,sha256=digest(self.path))

def process_video(source,output,models=('V25',),device='0',stride=1,progress=None,limit=None,backend_factory=Backend):
    source=Path(source).resolve();output=Path(output).resolve()
    if output.exists():raise FileExistsError('Choose a NEW output directory; prior results are immutable')
    if stride<1:raise ValueError('stride must be >=1')
    if not models or any(k not in set(MODEL_HASHES) for k in models):raise ValueError(f"Select from {'/'.join(SELECTABLE_MODELS)}")
    meta=info(source);output.mkdir(parents=True);samples=output/'samples';samples.mkdir()
    dump(output/'RUN_STATUS.json',dict(status='RUNNING',source=str(source),source_sha256=digest(source),stride=stride,limit=limit))
    loaded=time.perf_counter();backends={k:backend_factory(k,640,device) for k in models};load_seconds=time.perf_counter()-loaded
    trackers={k:VideoTracking() for k in models};writers={};logs={};csvhandles={};csvwriters={};summary={k:dict(raw_detections=Counter(),review_rows=0,unknown_head_rows=0,memory_rows=0,identity_risk_rows=0,large_group_boxes=0,vehicle_conflict_frames=0,bicycle_conflict_frames=0,raw_label_flips=0,stable_helmet_flips=0,raw_seconds=0.,pipeline_seconds=0.,tracking_seconds=0.) for k in models};last_labels={k:{} for k in models}
    started=time.perf_counter();timeline=output/'TIMELINE.jsonl';index=0;analyzed=0;sample_frames=[];raw_equal=True;first=None;previous=None
    failure_handle=(output/'FAILURE_CASES.csv').open('w',encoding='utf-8-sig',newline='');fw=csv.DictWriter(failure_handle,fieldnames=['model','frame_index','timestamp_s','track_id','flag','status']);fw.writeheader()
    try:
        for k in models:
            for view in ['raw','tracking','final']:writers[k,view]=Writer(output/f'{k}_{view}.mp4',meta)
            logs[k]=(output/f'{k}_FRAMES.jsonl').open('w',encoding='utf-8');csvhandles[k]=(output/f'{k}_TRACKS.csv').open('w',encoding='utf-8-sig',newline='');csvwriters[k]=csv.DictWriter(csvhandles[k],fieldnames=FIELDS);csvwriters[k].writeheader()
        with av.open(str(source)) as c,timeline.open('w',encoding='utf-8') as times:
            stream=c.streams.video[0]
            for index,decoded in enumerate(c.decode(video=0),1):
                if decoded.pts is None or getattr(decoded,'rotation',0):raise ValueError('Missing timestamp or rotated frame; refuse geometry guess')
                moment=decoded.pts*decoded.time_base
                if first is None:first=moment
                rel=moment-first
                if previous is not None and rel<=previous:raise ValueError('Non-monotonic timestamps')
                previous=rel;frame=decoded.to_ndarray(format='bgr24')
                if frame.shape[:2]!=(meta['height'],meta['width']):raise ValueError('Variable resolution')
                pixhash=hashlib.sha256(frame.tobytes()).hexdigest();is_analyzed=(index-1)%stride==0;analyzed+=int(is_analyzed)
                dur=decoded.duration*decoded.time_base or 1/Fraction(meta['fps'])
                times.write(json.dumps(dict(frame_index=index,source_pts=str(moment),relative_pts=str(rel),duration=str(dur),bgr_sha256=pixhash,analyzed=is_analyzed))+'\n')
                sample=is_analyzed and (index==1 or index%150==1)
                if sample:sample_frames.append(index);cv2.imencode('.jpg',frame)[1].tofile(str(samples/f'f{index:06d}_original.jpg'))
                for k in models:
                    result=None;t0=time.perf_counter()
                    if is_analyzed:
                        result=backends[k].analyze(frame.copy(),frame_index=index,fps=float(Fraction(meta['fps'])),conf=.25)
                        result['legacy_nominal_timestamp_s']=result.get('timestamp_s');result['timestamp_s']=float(rel);result['timestamp_source']='DECODED_PTS'
                    elapsed=time.perf_counter()-t0;summary[k]['pipeline_seconds']+=elapsed
                    raw=result['tv1_raw_detections'] if result else []
                    summary[k]['raw_seconds']+=getattr(backends[k]._pipeline.detector,'last_seconds',0.) if result else 0.
                    tr0=time.perf_counter();tracks,final=trackers[k].step(result,frame.shape[:2],index);summary[k]['tracking_seconds']+=time.perf_counter()-tr0
                    summary[k]['raw_detections'].update(d['label'] for d in raw)
                    for r in final:
                        flags=r.get('review_reasons',[]);summary[k]['review_rows']+=r['decision']=='REVIEW';summary[k]['unknown_head_rows']+=r['pool']=='H' and r['helmet_state']=='UNKNOWN';summary[k]['memory_rows']+=r['evidence_kind']=='TRACK_MEMORY';summary[k]['identity_risk_rows']+=r['id_ambiguous'];summary[k]['large_group_boxes']+='LARGE_GROUP_BOX_REVIEW_NOT_AUTOMATIC_ERROR' in flags
                        tid=r['track_id'];old=last_labels[k].get(tid) if tid else None
                        if r['pool']=='H' and r['evidence_kind']=='DETECTION' and tid:
                            if old:
                                summary[k]['raw_label_flips']+=old['raw_class']!=r['raw_class']
                                summary[k]['stable_helmet_flips']+=old['helmet'] in {'HELMET','NO_HELMET'} and r['helmet_state'] in {'HELMET','NO_HELMET'} and old['helmet']!=r['helmet_state']
                            last_labels[k][tid]=dict(raw_class=r['raw_class'],helmet=r['helmet_state'])
                        csvwriters[k].writerow(dict(model=k,frame_index=index,timestamp_s=float(rel),analyzed=is_analyzed,track_id=tid or '',pool=r['pool'],evidence_kind=r['evidence_kind'],source=r['source'],**{'class':r['raw_class']},confidence=r['conf'],helmet=r['helmet_state'],role=r['role_state'],bike_track_id=r['bike_track_id'] or '',decision=r['decision'],review_reasons=';'.join(flags),bbox=json.dumps(r['bbox']),id_status=r['id_status']))
                        for flag in flags:
                            if flag in {'ID_AMBIGUOUS','DUPLICATE_TRACK_RISK','BIKE_ASSOCIATION_CHANGED_REVIEW','TV1_TV2_CONFLICT','LARGE_GROUP_BOX_REVIEW_NOT_AUTOMATIC_ERROR','OVERLAPPING_BIKES_RELATION_REVIEW'}:fw.writerow(dict(model=k,frame_index=index,timestamp_s=float(rel),track_id=tid,flag=flag,status='RISK_OR_CONFLICT_NOT_GT_ERROR'))
                    conflicts=[b.get('vehicle_crosscheck',{}) for b in (result or {}).get('bikes',[]) if b.get('vehicle_crosscheck',{}).get('status')=='VEHICLE_CLASS_CONFLICT']
                    summary[k]['vehicle_conflict_frames']+=bool(conflicts)
                    summary[k]['bicycle_conflict_frames']+=any(v.get('best_conflict',{}).get('label')=='bicycle' for v in conflicts)
                    rec=dict(frame_index=index,timestamp_s=float(rel),analyzed=is_analyzed,bgr_sha256=pixhash,pipeline_seconds=elapsed,raw_yolo=raw,integration=result,tracking=tracks,final=final)
                    logs[k].write(json.dumps(rec,ensure_ascii=False,default=serial)+'\n')
                    for view,rows in [('raw',[]),('tracking',tracks),('final',final)]:
                        rendered=overlay(frame,k,view,index,float(rel),raw,rows,is_analyzed)
                        writers[k,view].frame(rendered,int(rel/Fraction(meta['time_base'])),Fraction(meta['time_base']),dur)
                        if sample:cv2.imencode('.jpg',rendered)[1].tofile(str(samples/f'f{index:06d}_{k}_{view}.jpg'))
                if hashlib.sha256(frame.tobytes()).hexdigest()!=pixhash:raise RuntimeError('Source frame mutated')
                if progress and (index==1 or index%30==0):progress(index,meta)
                if limit and index>=limit:break
        if not index:raise ValueError('No decoded frames')
        if not limit and meta['declared_frames'] and index!=meta['declared_frames']:raise ValueError('Decode did not reach declared frame count')
        processing_seconds=time.perf_counter()-started
        for w in writers.values():w.close()
        verify_started=time.perf_counter();videos=[w.verify(meta,timeline) for w in writers.values()]
        for k in models:
            summary[k]['tracks']=trackers[k].bank.summary();summary[k]['pipeline_fps']=analyzed/max(1e-9,summary[k]['pipeline_seconds'])
        report=dict(status='COMPLETED',experimental=True,source=str(source),source_sha256=digest(source),source_metadata=meta,frames_decoded=index,frames_analyzed=analyzed,stride=stride,complete_source=limit is None,settings=dict(imgsz=640,conf=.25,nms_iou=.7,rect=False,half=False,max_det=300,device=device,tracker='Ultralytics BYTETracker; separate B/H/R pools',track_buffer=6),models={k:dict(sha256=MODEL_HASHES[k],**summary[k]) for k in models},load_seconds=load_seconds,processing_seconds=processing_seconds,end_to_end_fps=index/processing_seconds,export_verification_seconds=time.perf_counter()-verify_started,videos=videos,sample_frames=sample_frames,metrics_status='NO_GT_NO_ACCURACY_OR_ID_SWITCH_METRIC',streaming='One decoded BGR frame at a time; logs and encoders streamed to disk; no frame collection in RAM',audio='OMITTED',memory_policy='TRACK_MEMORY is UNKNOWN/REVIEW; skipped frames display NOT ANALYZED with no boxes')
        dump(output/'SUMMARY.json',report);dump(output/'RUN_STATUS.json',dict(status='COMPLETED'));return report
    except Exception as exc:
        dump(output/'RUN_STATUS.json',dict(status='FAILED',error=f'{type(exc).__name__}: {exc}',last_frame=index))
        raise
    finally:
        for f in [*logs.values(),*csvhandles.values(),failure_handle]:f.close()
        for w in writers.values():
            try:w.container.close()
            except Exception:pass
