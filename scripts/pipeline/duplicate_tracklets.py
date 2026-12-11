"""Audit rare co-visible duplicate boxes without relaxing distinct-fruit conflicts."""
from collections import defaultdict, Counter
import numpy as np
from .stable_tracking import box,area,intersection,iou,project

class DuplicateOverlap:
    def __init__(self,tracks,motion=None,sparse=False,bracketed=False):
        self.frames={t:{int(r["frame"]):box(r) for r in seq if not sparse or (str(r["predicted"]).lower()=="false" and int(r["missed_frames"])==0)} for t,seq in tracks.items()}
        self.audit={}
        self.motion=motion or {}
        self.sparse=sparse
        self.bracketed=bracketed

    def sparse_support(self,x,y):
        """Independent motion-compensated support across the short track."""
        short,long=sorted((x,y),key=len)
        if not short or not long:return []
        if len(short)*4>len(long) or max(short)-min(short)>30 or min(short)<min(long) or max(short)>max(long):return []
        anchors=sorted(long)
        evidence=[]
        for fr,u in sorted(short.items()):
            if fr in long:continue
            candidates=sorted((k for k in anchors if abs(k-fr)<=15),key=lambda k:(abs(k-fr),k))
            # Nearest usable observation in the same camera-motion segment.
            v=None;source=None
            for k in candidates:
                v=project(long[k],k,fr,self.motion)
                if v is not None and np.isfinite(v).all() and area(v)>0:
                    source=k;break
                v=None
            if v is None:continue
            sm,lg=sorted((u,v),key=area)
            containment=intersection(sm,lg)/max(1,area(sm))
            center=(sm[:2]+sm[2:])/2
            inside=bool(np.all(center>=lg[:2]) and np.all(center<=lg[2:]))
            ratio=area(sm)/max(1,area(lg))
            good=containment>=.65 and inside and ratio>=.12
            evidence.append(dict(frame=fr,reference_frame=source,containment=round(float(containment),6),center_inside=inside,area_ratio=round(float(ratio),6),supported=bool(good)))
        return evidence

    def bracket_projection(self,obs,start,end,fr):
        before=[k for k in obs if start-10<=k<start]
        after=[k for k in obs if end<k<=end+10]
        if not before or not after:return None
        a,b=max(before),min(after)
        pa=project(obs[a],a,fr,self.motion)
        pb=project(obs[b],b,fr,self.motion)
        if pa is None or pb is None or not np.isfinite(pa).all() or not np.isfinite(pb).all():return None
        if min(area(pa),area(pb))<=0:return None
        t=(fr-a)/(b-a)
        return (1-t)*pa+t*pb,pa,pb,a,b

    def bracketed_support(self,a,b,score):
        short_id,long_id=sorted((a,b),key=lambda tid:len(self.frames[tid]))
        short,long=self.frames[short_id],self.frames[long_id]
        if not short or not long:return False,[]
        start,end=min(short),max(short)
        shared=short.keys()&long.keys()
        if not (score>=.80 and 3<=len(short)<=10 and end-start<=12
                and len(long)>=max(30,8*len(short))
                and 1<=len(shared)<=.5*len(short) and len(short)-len(shared)>=2):
            return False,[]
        evidence=[]
        for fr,u in sorted(short.items()):
            projected=self.bracket_projection(long,start,end,fr)
            if projected is None:return False,evidence
            expected,pa,pb,left,right=projected
            val=float(iou(u,expected))
            before=float(iou(u,pa));after=float(iou(u,pb))
            consistency=float(iou(pa,pb))
            rivals=[]
            # Check every competing real observation; additionally check
            # independently bracketed long trajectories even if missing here.
            for tid,obs in self.frames.items():
                if tid in (short_id,long_id):continue
                options=[]
                if fr in obs:options.append(float(iou(u,obs[fr])))
                if len(obs)>=30:
                    other=self.bracket_projection(obs,start,end,fr)
                    if other is not None:options.append(float(iou(u,other[0])))
                if options:rivals.append((max(options),tid))
            rival,rival_id=max(rivals,default=(0.,None),key=lambda x:x[0])
            supported=val>=.40 and min(before,after)>=.35 and consistency>=.45 and val-rival>=.15
            evidence.append(dict(frame=fr,short_track=short_id,long_track=long_id,anchor_frames=[left,right],
                iou_expected=round(val,6),iou_before=round(before,6),iou_after=round(after,6),
                anchor_consistency=round(consistency,6),competing_track=rival_id,
                competing_iou=round(rival,6),margin=round(val-rival,6),
                actual_covisible=fr in long,supported=bool(supported)))
        ok=(all(r["supported"] for r in evidence) and
            np.mean([r["iou_expected"] for r in evidence])>=.50 and
            any(not r["actual_covisible"] and r["iou_expected"]>=.80 for r in evidence))
        return bool(ok),evidence

    def __call__(self,a,b,score):
        key=tuple(sorted((a,b)))
        if key in self.audit:return self.audit[key]["verified"]
        x,y=(self.frames[t] for t in key)
        shared=sorted(x.keys()&y.keys())
        measurements=[]
        for fr in shared:
            u,v=x[fr],y[fr]
            small,large=sorted((u,v),key=area)
            sm,lg=area(small),area(large)
            containment=intersection(u,v)/max(1,sm)
            center=(small[:2]+small[2:])/2
            # Center must actually lie inside the larger observation.
            inside=bool(np.all(center>=large[:2]) and np.all(center<=large[2:]))
            measurements.append(dict(frame=fr,iou=round(float(iou(u,v)),6),
                containment=round(float(containment),6),center_inside=inside,
                area_ratio=round(float(sm/max(1,lg)),6)))
        overlap_fraction=len(shared)/max(1,min(len(x),len(y)))
        strong=sum(m["containment"]>=.80 and m["center_inside"] and m["area_ratio"]>=.12 for m in measurements)
        # Require consistent containment, not just similar color or a short
        # temporal overlap. The same actual frame is already aligned.
        ok=(score>=.95 and len(shared)>=3 and overlap_fraction<=.20
            and strong>=.75*len(shared)
            and all(m["containment"]>=.65 and m["center_inside"] and m["area_ratio"]>=.12 for m in measurements))
        sparse_evidence=[]
        sparse_ok=False
        if self.sparse and not ok and 1<=len(shared)<=2 and score>=.96 and overlap_fraction<=.20 and all(m["containment"]>=.95 and m["center_inside"] and m["area_ratio"]>=.20 for m in measurements):
            sparse_evidence=self.sparse_support(x,y)
            supported=sum(m["supported"] for m in sparse_evidence)
            possible=min(len(x),len(y))-len(shared)
            sparse_ok=(supported>=3 and supported>=.60*possible and supported>=.80*len(sparse_evidence))
        ok=ok or sparse_ok
        bracket_ok=False;bracket_evidence=[]
        if self.bracketed and not ok:
            bracket_ok,bracket_evidence=self.bracketed_support(a,b,score)
            ok=ok or bracket_ok
        self.audit[key]=dict(track_id_a=key[0],track_id_b=key[1],
            similarity=round(float(score),6),shared_frames=shared,
            overlap_fraction=round(overlap_fraction,6),measurements=measurements,
            verified=bool(ok))
        if self.sparse:self.audit[key].update(sparse_overlap_verified=bool(sparse_ok),motion_support=sparse_evidence)
        if self.bracketed:self.audit[key].update(bracketed_verified=bool(bracket_ok),bracketed_support=bracket_evidence)
        return bool(ok)

def unique_global_observations(rows,identity):
    """After verified merges retain one real observation per global ID/frame.
    Keep the larger observed bbox to retain the complete visible fruit.
    Preserve original tracking and crop CSVs; return explicit removal audit.
    """
    groups=defaultdict(list)
    lengths=Counter(int(r["track_id"]) for r in rows)
    for r in rows:
        tid=int(r["track_id"])
        groups[(int(r["frame"]),identity.get(tid,("local",tid)))].append(r)
    kept=[];audit=[]
    for (fr,gid),seq in groups.items():
        winner=max(seq,key=lambda r:(area(box(r)),lengths[int(r["track_id"])],-int(r["track_id"])))
        kept.append(winner)
        for r in seq:
            if r is not winner:audit.append(dict(frame=fr,global_id=gid,
                kept_local_id=int(winner["track_id"]),suppressed_local_id=int(r["track_id"])))
    return sorted(kept,key=lambda r:(int(r["frame"]),int(r["track_id"]))),audit
