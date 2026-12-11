"""Video-wide apparent fruit size classification under a comparable-distance assumption.

No flower proximity or bunch vote. Optional nearby-reference exclusion
uses observed geometry only to veto size comparisons, never to assign class.
High-confidence mature references are frozen before size decisions. This is
an experimental image-size heuristic, not physical size or a calibrated model.
"""
from collections import defaultdict, Counter
from itertools import combinations
from statistics import median
import math
import numpy as np
from .bunch_context import box, geometry, FRUITS

MATURE,YOUNG=FRUITS
MIN_FRAMES=5
MIN_REFERENCES=2
REFERENCE_CONFIDENCE=.95
SIZE_RATIO=1.0
SIZE_QUANTILE=.75
MIN_QUALITY=.35

def reference_proximity(g,h,rects):
    shared=sorted(rects[g].keys()&rects[h].keys())
    distances=[geometry(rects[g][fr],rects[h][fr])[0] for fr in shared]
    fraction=sum(d<=2.5 for d in distances)/len(distances) if distances else None
    # Repeated observed proximity is a veto, not class evidence.
    # No simultaneous observations does not establish physical separation.
    excluded=len(distances)>=5 and fraction>=.80
    return dict(reference_id=h,shared_frames=len(shared),
        median_normalized_distance=median(distances) if distances else None,
        near_fraction=fraction,excluded=bool(excluded),
        relation="NEAR_EXCLUDED" if excluded else "NOT_ESTABLISHED_NEAR" if len(shared)>=5 else "INSUFFICIENT_COVISIBLE_EVIDENCE")

def local_bunch_votes(original,eligible,rects):
    """Conservative local group evidence from real joint observations.

    A candidate group is not verified botanical bunch membership. Require
    repeated mutually close triples, no transitive chaining or relabelled votes.
    """
    edges={}
    for a,b in combinations(sorted(eligible),2):
        shared=rects[a].keys()&rects[b].keys()
        close=set()
        for fr in shared:
            d,_,ov=geometry(rects[a][fr],rects[b][fr])
            if d<=2.5 and ov<=.70:close.add(fr)
        if len(close)>=5 and len(close)>=.80*len(shared):edges[a,b]=close
    def edge(a,b):return edges.get(tuple(sorted((a,b))),set())
    votes={}
    for g in sorted(eligible):
        neighbors=sorted(h for h in eligible if h!=g and edge(g,h))
        joint=[]
        for a,b in combinations(neighbors,2):
            frames=edge(g,a)&edge(g,b)&edge(a,b)
            if len(frames)>=5:joint.append((a,b,len(frames)))
        if not joint:continue
        members=sorted({g}|{h for a,b,_ in joint for h in (a,b)})
        counts=Counter(original[h]["final_class"] for h in members)
        proposed,n=counts.most_common(1)[0]
        supporters=[(a,b,k) for a,b,k in joint if all(original[h]["final_class"]==proposed and float(original[h]["prob_"+proposed])>=.65 for h in (a,b))]
        accepted=n*2>len(members) and n/len(members)>=2/3 and bool(supporters)
        votes[g]=dict(members=members,joint_pairs=[dict(ids=[a,b],joint_frames=k) for a,b,k in joint],
            votes=dict(counts),proposed_class=proposed if accepted else None,
            support_ids=sorted({h for a,b,_ in supporters for h in (a,b)}) if accepted else [],
            accepted=bool(accepted))
    return votes

def independent_refine(inventory,observed,mapping,quality,width,height,exclude_nearby=False,bunch_first=False):
    original={r["global_id"]:dict(r) for r in inventory}
    result={g:dict(r) for g,r in original.items()}
    eligible={g for g,r in original.items() if r["final_class"] in FRUITS}
    observations=defaultdict(dict)
    rects=defaultdict(dict)
    for r in observed:
        if str(r["predicted"]).lower()!="false" or int(r["missed_frames"])!=0:continue
        tid,fr=int(r["track_id"]),int(r["frame"])
        g=mapping.get(tid)
        if g not in eligible:continue
        rect=box(r)
        if rect is None:continue
        if exclude_nearby or bunch_first:
            prior=rects[g].get(fr)
            if prior is None or (rect[2]-rect[0])*(rect[3]-rect[1])>(prior[2]-prior[0])*(prior[3]-prior[1]):rects[g][fr]=rect
        q=quality.get((tid,fr))
        if q is None:continue
        score=float(q["quality_score"])
        if not math.isfinite(score) or score<MIN_QUALITY:continue
        if str(q["boundary_clipped"]).lower() not in ("0","false"):continue
        x,y,X,Y=rect
        if x<=1 or y<=1 or X>=width-1 or Y>=height-1:continue
        size=math.sqrt((X-x)*(Y-y)/(width*height))
        # One real measurement per identity/frame, prefer the larger valid box.
        if fr not in observations[g] or size>observations[g][fr]:
            observations[g][fr]=size
    stats={}
    for g in sorted(eligible):
        v=list(observations[g].values())
        stats[g]=dict(valid_frames=len(v),size_p75=float(np.quantile(v,SIZE_QUANTILE)) if len(v)>=MIN_FRAMES else None,
            size_median=float(np.median(v)) if v else None,
            size_min=min(v) if v else None,size_max=max(v) if v else None)
    bunch=local_bunch_votes(original,eligible,rects) if bunch_first else {}
    refs=sorted(g for g in eligible if stats[g]["size_p75"] is not None
                and original[g]["final_class"]==MATURE
                and float(original[g]["prob_"+MATURE])>=REFERENCE_CONFIDENCE
                and bunch.get(g,{}).get("proposed_class")!=YOUNG)
    # Equal contribution per reference Global ID, not per video frame.
    audit=[];detail=[]
    for g,r in original.items():
        before=r["final_class"];proposed="";support=[];ratio=None
        reason="NON_FRUIT_PRESERVED"
        proximity=[]
        used_refs=refs[:]
        if exclude_nearby and g in eligible and g not in refs:
            proximity=[reference_proximity(g,h,rects) for h in refs]
            used_refs=[r["reference_id"] for r in proximity if not r["excluded"]]
        reference_size=median(stats[h]["size_p75"] for h in used_refs) if len(used_refs)>=MIN_REFERENCES else None
        if g in eligible:
            s=stats[g]["size_p75"]
            if g in bunch:
                v=bunch[g]
                if v["accepted"]:
                    proposed=v["proposed_class"];support=v["support_ids"]
                    reason="BUNCH_JOINT_CONSENSUS" if proposed!=before else "BUNCH_JOINT_AGREES"
                    if proposed!=before:
                        result[g].update(final_class=proposed,status="CONFIRMED_CONTEXT",class_confidence=float(r["prob_"+proposed]))
                else:reason="BUNCH_AMBIGUOUS_PRESERVE"
            elif s is None:reason="SIZE_INSUFFICIENT_OBSERVATIONS"
            elif g in refs and (exclude_nearby or reference_size is not None):
                reason="MATURE_REFERENCE_PRESERVED"
            elif reference_size is None:
                reason="SIZE_NEARBY_REFERENCES_EXCLUDED" if exclude_nearby and len(refs)>=MIN_REFERENCES else "SIZE_INSUFFICIENT_MATURE_REFERENCES"
            else:
                ratio=s/reference_size
                support=used_refs[:]
                proposed=YOUNG if ratio<SIZE_RATIO else MATURE
                reason="SIZE_SMALLER_THAN_MATURE_REFERENCE" if proposed==YOUNG else "SIZE_AT_LEAST_MATURE_REFERENCE"
                if proposed!=before:
                    result[g].update(final_class=proposed,status="CONFIRMED_CONTEXT",class_confidence=float(r["prob_"+proposed]))
        audit.append(dict(global_id=g,before_class=before,before_status=r["status"],
            after_class=result[g]["final_class"],after_status=result[g]["status"],
            proposed_class=proposed,support_ids="|".join(support),nearby_anchor_ids="",reason=reason,bunch_id=""))
        if g in eligible:
            detail.append(dict(global_id=g,**stats[g],reference_ids=used_refs,
                reference_size_p75_median=reference_size,relative_size=ratio,
                size_ratio_threshold=SIZE_RATIO,is_mature_reference=g in refs,
                before_class=before,after_class=result[g]["final_class"],reason=reason,
                observations=[dict(frame=fr,normalized_size=v) for fr,v in sorted(observations[g].items())]))
            if exclude_nearby:detail[-1].update(all_reference_ids=refs,excluded_nearby_reference_ids=[r["reference_id"] for r in proximity if r["excluded"]],reference_proximity=proximity)
            if bunch_first:detail[-1].update(bunch_evidence=bunch.get(g),size_rule_applied=g not in bunch and ratio is not None)
    return list(result.values()),audit,detail
