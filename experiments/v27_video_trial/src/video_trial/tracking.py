from __future__ import annotations
from collections import Counter
from types import SimpleNamespace
import numpy as np

# Fail visibly if dependency is missing; do not let Ultralytics auto-install it.
import lap
from ultralytics.trackers.byte_tracker import BYTETracker
from ultralytics.engine.results import Boxes

def iou(a,b):
    v=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return v/max(1e-9,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-v)

class TrackBank:
    """Separate bike, head and recovered-person pools, not separate helmet classes.

    Raw observed boxes are preserved. Lost tracks show the last *observed* box,
    never a newly invented head box, and are explicitly UNKNOWN / TRACK_MEMORY.
    ByteTrack identity is provisional, not verified physical-person identity.
    """
    def __init__(self,buffer=6):
        self.buffer=buffer
        args=SimpleNamespace(track_high_thresh=.5,track_low_thresh=.1,new_track_thresh=.5,track_buffer=buffer,match_thresh=.7,fuse_score=True)
        self.trackers={k:BYTETracker(args) for k in ['B','H','R']}
        self.memory={};self.stats={};self.frame=0
    def update(self,observations,shape,index):
        if index!=self.frame+1:raise ValueError('Tracker must receive EVERY sequential frame, including skipped ones')
        self.frame=index;out=[];seen=set()
        for pool,tracker in self.trackers.items():
            obs=[o for o in observations if o['pool']==pool]
            arr=np.array([[*o['bbox'],o['conf'],0] for o in obs],dtype=np.float32).reshape(-1,6)
            tracks=tracker.update(Boxes(arr,shape).numpy())
            indices={int(t[-1]):t for t in tracks}
            previous=[m for key,m in self.memory.items() if key.startswith(pool) and index-m['last_frame']<=self.buffer]
            for j,o in enumerate(obs):
                t=indices.get(j);tid=f'{pool}{int(t[4])}' if t is not None else None
                reasons=list(o.get('review_reasons',[]))
                overlaps=sorted((iou(o['bbox'],m['bbox']) for m in previous),reverse=True)
                ambiguous=len(overlaps)>1 and overlaps[1]>.25 and overlaps[0]-overlaps[1]<.15
                duplicate=any(j!=k and iou(o['bbox'],other['bbox'])>.6 for k,other in enumerate(obs))
                if ambiguous:reasons.append('ID_AMBIGUOUS')
                if duplicate:reasons.append('DUPLICATE_TRACK_RISK')
                row={**o,'track_id':tid,'evidence_kind':'DETECTION','id_status':'PROVISIONAL' if tid else 'PENDING_TRACK','review_reasons':sorted(set(reasons)),'id_ambiguous':ambiguous or duplicate,'last_seen_frame':index,'age_missing':0}
                if tid:
                    old=self.memory.get(tid)
                    if old and index-old['last_frame']>1:row['review_reasons'].append('REACQUIRED_ID_REVIEW');row['id_ambiguous']=True
                    self.memory[tid]={'bbox':list(o['bbox']),'last_frame':index,'row':row}
                    stat=self.stats.setdefault(tid,dict(pool=pool,first_frame=index,last_frame=index,observations=0,uncertain_frames=0))
                    stat['last_frame']=index;stat['observations']+=1;stat['uncertain_frames']+=int(row['id_ambiguous'])
                    seen.add(tid)
                out.append(row)
        for tid,m in list(self.memory.items()):
            age=index-m['last_frame']
            if age>self.buffer:del self.memory[tid];continue
            if tid not in seen:
                out.append({**m['row'],'conf':None,'track_id':tid,'bbox':m['bbox'],'evidence_kind':'TRACK_MEMORY','id_status':'LOST_UNVERIFIED','age_missing':age,'last_seen_frame':m['last_frame'],'id_ambiguous':True,'review_reasons':['TRACK_LOST','NO_CURRENT_DETECTION'],'head_check':{},'bike_index':None})
        return out
    def summary(self):
        return {'tracklets_by_pool':dict(Counter(s['pool'] for s in self.stats.values())),
                'tracklets_with_at_least_3_observations':dict(Counter(s['pool'] for s in self.stats.values() if s['observations']>=3)),
                'identity_policy':'PROVISIONAL_TRACKLETS_NOT_VERIFIED_UNIQUE_PEOPLE; R recovered may overlap identities in H; never add the pools to claim unique humans',
                'tracklets':self.stats}

class TemporalEvidence:
    """Consecutive supported evidence; no silent TV1/TV2 conflict override."""
    def __init__(self):self.states={}
    def update(self,row,index,bike_id):
        tid=row['track_id'];reasons=set(row.get('review_reasons',[]))
        out={**row,'helmet_state':'UNKNOWN','role_state':'UNKNOWN','bike_track_id':bike_id,'decision':'REVIEW','role_verification':'NOT_HUMAN_VERIFIED'}
        if row['pool']!='H':
            if row['pool']=='R':reasons.add('HEAD_LOCATOR_UNAVAILABLE')
            out['review_reasons']=sorted(reasons);return out
        if tid is None:reasons.add('NO_STABLE_TRACK');out['review_reasons']=sorted(reasons);return out
        state=self.states.setdefault(tid,dict(helmet=None,streak=0,stable=None,weak=0,role=None,role_streak=0,bike=None,last=index-1))
        if index-state['last']!=1:state.update(helmet=None,streak=0,stable=None,role=None,role_streak=0)
        state['last']=index
        head=row.get('head_check',{})
        rawhelmet=row.get('raw_helmet')
        conflict=head.get('status')=='ok' and head.get('helmet')!=rawhelmet
        invalid=row['evidence_kind']!='DETECTION' or row['id_ambiguous'] or conflict or 'vehicle_class_conflict' in reasons or 'VEHICLE_CLASS_CONFLICT' in reasons
        if conflict:reasons.add('TV1_TV2_CONFLICT')
        if invalid:
            state.update(helmet=None,streak=0,stable=None,weak=0,role=None,role_streak=0,bike=None)
            out['review_reasons']=sorted(reasons);return out
        valid=head.get('status')=='ok' and float(head.get('conf',0))>=.75 and float(row['conf'])>=.6
        if valid:
            state['weak']=0
            if state['helmet']==rawhelmet:state['streak']+=1
            else:state['helmet']=rawhelmet;state['streak']=1
            threshold=3 if rawhelmet else 5
            if state['streak']>=threshold:state['stable']=rawhelmet
            elif state['stable'] is not None and state['stable']!=rawhelmet:
                reasons.add('TEMPORAL_TRANSITION_REVIEW')
        else:
            state['weak']+=1;state['helmet']=None;state['streak']=0;reasons.add('WEAK_OR_UNAVAILABLE_HEAD_EVIDENCE')
            if state['weak']>3:state['stable']=None
        if state['stable'] is not None:out['helmet_state']='HELMET' if state['stable'] else 'NO_HELMET'
        else:reasons.add('INSUFFICIENT_CONSECUTIVE_HELMET_EVIDENCE')
        role=row.get('resolved_role','unknown')
        rolevalid=role in {'driver','p1'} and bike_id is not None and not row.get('association_ambiguous',False)
        if state['bike'] is not None and bike_id!=state['bike']:
            reasons.add('BIKE_ASSOCIATION_CHANGED_REVIEW');state['role_streak']=0
        if rolevalid:
            state['role_streak']=state['role_streak']+1 if state['role']==role and state['bike']==bike_id else 1
            state['role']=role;state['bike']=bike_id
            if state['role_streak']>=3:out['role_state']='DRIVER' if role=='driver' else 'PILLION'
        else:state['role']=None;state['role_streak']=0;state['bike']=None
        if out['role_state']=='UNKNOWN':reasons.add('ROLE_UNVERIFIED')
        # Existing integration warnings are never silently removed by smoothing.
        if not reasons and out['role_state']!='UNKNOWN' and out['helmet_state']!='UNKNOWN':
            out['decision']='SUSPECTED_NO_HELMET' if out['helmet_state']=='NO_HELMET' else 'HELMET_EVIDENCE'
        out['support_streak']=state['streak'];out['review_reasons']=sorted(reasons)
        return out

def exact(a,b):return len(a)==len(b) and max(abs(x-y) for x,y in zip(a,b))<1e-3

def observations(result,shape):
    """Attach TV2/TV3 facts to raw boxes by exact geometry, never nearest filename/index guesses."""
    obs=[];bikes=result.get('bikes',[]);people=[]
    for i,b in enumerate(bikes):
        for p in b.get('riders',[]):people.append((p,i,b))
    people += [(p,None,{}) for p in result.get('unassigned_riders',[])]
    for n,d in enumerate(result['tv1_raw_detections']):
        box=[d[k] for k in ['x1','y1','x2','y2']];bike=d['label']=='motorcycle';reasons=[];bi=None;head={};role='unknown';amb=False
        if bike:
            matches=[(i,b) for i,b in enumerate(bikes) if exact(b['bbox'],box)]
            if len(matches)==1:bi,b=matches[0];reasons+=b.get('review_reasons',[])
            else:reasons.append('NOT_UNIQUE_PRIMARY_BIKE')
            if (box[2]-box[0])*(box[3]-box[1])/(shape[0]*shape[1])>.45:reasons.append('LARGE_GROUP_BOX_REVIEW_NOT_AUTOMATIC_ERROR')
        else:
            matches=[(p,i,b) for p,i,b in people if exact(p['bbox'],box)]
            if len(matches)==1:
                p,bi,b=matches[0];head=p.get('head_check',{});role=p.get('role','unknown');reasons+=p.get('review_reasons',[])
                amb='ambiguous_bike_match' in b.get('review_reasons',[]) or bi is None
                if b.get('vehicle_crosscheck',{}).get('status')=='VEHICLE_CLASS_CONFLICT':reasons.append('VEHICLE_CLASS_CONFLICT')
            else:reasons.append('NO_UNIQUE_PRIMARY_HEAD_CHECK');amb=True
        obs.append(dict(pool='B' if bike else 'H',raw_index=n,bbox=box,raw_class=d['label'],conf=d['conf'],raw_helmet=None if bike else not d['label'].endswith('no_helmet'),head_check=head,resolved_role=role,bike_index=bi,association_ambiguous=amb,source='TV1_RAW',review_reasons=reasons))
    # Recovery observations keep their full-person boxes; no inferred head/role.
    recovered=[(p,i) for i,b in enumerate(bikes) for p in b.get('recovered_riders',[])]+[(p,None) for p in result.get('recovered_unassigned_people',[])]
    for p,bi in recovered:
        obs.append(dict(pool='R',raw_index=None,bbox=p['bbox'],raw_class='person',conf=p['conf'],raw_helmet=None,head_check=p.get('head_check',{}),resolved_role='unknown',bike_index=bi,association_ambiguous=True,source='COCO_RECOVERY',review_reasons=['HEAD_LOCATOR_UNAVAILABLE','RECOVERED_ROLE_UNKNOWN']))
    return obs

class VideoTracking:
    def __init__(self):self.bank=TrackBank();self.temporal=TemporalEvidence()
    def step(self,result,shape,index):
        rows=self.bank.update(observations(result,shape) if result else [],shape,index)
        bikes={r['bike_index']:r for r in rows if r['pool']=='B' and r['evidence_kind']=='DETECTION' and r['bike_index'] is not None and r['track_id'] and not r['id_ambiguous']}
        for r in rows:
            if r['pool']=='H' and r['bike_index'] in bikes:
                b=bikes[r['bike_index']]
                if any(other is not b and iou(other['bbox'],b['bbox'])>.5 for other in bikes.values()):
                    r['association_ambiguous']=True;r['review_reasons'].append('OVERLAPPING_BIKES_RELATION_REVIEW')
        final=[]
        for row in rows:
            b=bikes.get(row['bike_index']);bid=b['track_id'] if b and not row.get('association_ambiguous') else None
            final.append(self.temporal.update(row,index,bid))
        # Expire temporal state when tracker memory expires, so old evidence cannot return later.
        self.temporal.states={k:v for k,v in self.temporal.states.items() if k in self.bank.memory}
        return rows,final
