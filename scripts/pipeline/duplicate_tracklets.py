"""Audit rare co-visible duplicate boxes without relaxing distinct-fruit conflicts."""
from collections import defaultdict, Counter
import numpy as np
from .stable_tracking import box,area,intersection,iou

class DuplicateOverlap:
    def __init__(self,tracks):
        self.frames={t:{int(r["frame"]):box(r) for r in seq} for t,seq in tracks.items()}
        self.audit={}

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
        self.audit[key]=dict(track_id_a=key[0],track_id_b=key[1],
            similarity=round(float(score),6),shared_frames=shared,
            overlap_fraction=round(overlap_fraction,6),measurements=measurements,
            verified=bool(ok))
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
