"""Audit rare co-visible duplicate boxes without relaxing distinct-fruit conflicts."""
from collections import defaultdict, Counter
import numpy as np
from .stable_tracking import box,area,intersection,iou,project

class DuplicateOverlap:
    def __init__(self,tracks,motion=None,sparse=False):
        self.frames={t:{int(r["frame"]):box(r) for r in seq if not sparse or (str(r["predicted"]).lower()=="false" and int(r["missed_frames"])==0)} for t,seq in tracks.items()}
        self.audit={}
        self.motion=motion or {}
        self.sparse=sparse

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
        self.audit[key]=dict(track_id_a=key[0],track_id_b=key[1],
            similarity=round(float(score),6),shared_frames=shared,
            overlap_fraction=round(overlap_fraction,6),measurements=measurements,
            verified=bool(ok))
        if self.sparse:self.audit[key].update(sparse_overlap_verified=bool(sparse_ok),motion_support=sparse_evidence)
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
