"""V4-012 identity association. Heuristic, not a trained physical-ID model."""
from collections import Counter
import numpy as np
from .global_reid_yield import CLASSES, DSU
from .stable_tracking import box, project, iou

def continuity(a,b,motion):
    """Positive evidence only: short gap with unique-looking projected overlap."""
    if int(a[-1]["frame"]) < int(b[0]["frame"]):
        x,y=a[-1],b[0]
    elif int(b[-1]["frame"]) < int(a[0]["frame"]):
        x,y=b[-1],a[0]
    else:
        return False
    fr,to=int(x["frame"]),int(y["frame"])
    if not 0<to-fr<=30:
        return False
    projected=project(box(x),fr,to,motion)
    return projected is not None and iou(projected,box(y))>=.55

def associate(features,observed,means,threshold,spatial=None,deep=None,background=None,duplicate_overlap=None):
    """Fused cosine ranks candidates; local continuity rescues appearance drift.
    Exact frame overlap is always forbidden. Avoid distant ambiguous or weak
    transitive chains; no blanket time-span, class-stage or motion veto.
    """
    ids=sorted(features)
    dsu=DSU(ids)
    if not ids:
        return dsu,[],Counter(),np.empty((0,0)),ids
    hsv=np.stack([features[i] for i in ids])
    sims=np.clip(hsv@hsv.T,-1,1)
    edges=[]
    scores={}
    local={}
    for x,a in enumerate(ids):
        for y in range(x+1,len(ids)):
            b=ids[y]
            h=float(sims[x,y])
            has_deep=deep is not None and a in deep and b in deep
            d=float(np.clip(deep[a]@deep[b],-1,1)) if has_deep else None
            score=.40*h+.60*d if has_deep else h
            # No independent deep threshold; missing deep evidence needs a
            # stronger appearance edge unless short-gap continuity supports it.
            link=bool(spatial and not (observed[a]&observed[b]) and spatial(a,b)
                      and h>=.45 and (d is None or d>=.50))
            key=(a,b)
            scores[key]=score
            local[key]=link
            sims[x,y]=sims[y,x]=score
            if link or score>=max(threshold,.88 if not has_deep else threshold):
                edges.append((link,score,a,b))
    def key(a,b):return tuple(sorted((a,b)))
    duplicates=set()
    if duplicate_overlap is not None:
        for link,score,a,b in edges:
            if observed[a]&observed[b] and duplicate_overlap(a,b,score):
                duplicates.add((a,b))
    def conflict(a,b):
        return bool(observed[a]&observed[b]) and key(a,b) not in duplicates
    edges.sort(key=lambda z:(key(z[2],z[3]) not in duplicates,not z[0],-z[1],z[2],z[3]))
    def flower_conflict(a,b):
        pa,pb=means[a],means[b]
        return ((pa[0]>=.85 and pb[0]<=.10 and max(pb[1:])>=.85)
                or (pb[0]>=.85 and pa[0]<=.10 and max(pa[1:])>=.85))
    verified={}
    if background is not None:
        for link,score,a,b in edges:
            if (a,b) in duplicates:
                verified[a,b]=True
            elif not (observed[a]&observed[b]):
                verified[a,b]=bool(background(a,b,link))
    neighbors={}
    for link,score,a,b in edges:
        if conflict(a,b) or (background is not None and not verified.get((a,b),False)):continue
        neighbors.setdefault(a,[]).append((b,link,score))
        neighbors.setdefault(b,[]).append((a,link,score))
    def ambiguous(a,b,link,score):
        return any(c!=b and conflict(b,c)
                   and (other_link or not link) and s>=score-.03
                   for c,other_link,s in neighbors.get(a,[]))
    decisions=[]
    totals=Counter()
    for link,score,a,b in edges:
        pa,pb=dsu.find(a),dsu.find(b)
        if pa==pb:
            result="ALREADY_SAME_GLOBAL_ID"
        else:
            ma,mb=dsu.member[pa],dsu.member[pb]
            cross=[(i,j) for i in ma for j in mb]
            if any(conflict(i,j) for i,j in cross):
                result="BLOCKED_SAME_FRAME"
            elif background is not None and not verified.get((a,b),False):
                result="BLOCKED_UNVERIFIED_BACKGROUND"
            elif any(flower_conflict(i,j) for i,j in cross):
                result="BLOCKED_FLOWER_FRUIT_CONFLICT"
            elif ambiguous(a,b,link,score) or ambiguous(b,a,link,score):
                result="BLOCKED_COMPETING_COVISIBLE_MATCH"
            elif not link and any(scores[key(i,j)]<max(.50,threshold-.10)
                                  and not local[key(i,j)] for i,j in cross):
                result="BLOCKED_WEAK_CHAIN"
            else:
                outcome=dsu.merge(a,b,observed,same_frame_only=True,allow_overlap=lambda i,j:key(i,j) in duplicates)
                if outcome!="MERGED":raise RuntimeError(f"Unexpected merge: {outcome}")
                result="AUTO_MERGED"
        totals[result]+=1
        decisions.append(dict(track_id_a=a,track_id_b=b,similarity=round(score,6),
            class_a=CLASSES[int(means[a].argmax())],class_b=CLASSES[int(means[b].argmax())],
            first_frame_a=min(observed[a]),last_frame_a=max(observed[a]),
            first_frame_b=min(observed[b]),last_frame_b=max(observed[b]),
            crop_a="",crop_b="",decision=result,
            reason="verified_duplicate_overlap" if (a,b) in duplicates else (("background_verified" if verified.get((a,b),False) else "background_not_verified") if background is not None else ("local_motion_continuity" if link else "fused_appearance"))))
    return dsu,decisions,totals,sims,ids
