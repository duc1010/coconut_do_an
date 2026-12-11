"""V4-018: quality-weighted classification and conservative spatial maturity evidence.

No learned scale/depth/stalk detector; these are explicit, experimental
heuristics. Never modify physical identities or raw per-crop predictions.
"""
from collections import defaultdict, Counter
from itertools import combinations
from statistics import median
import math
import numpy as np
from .global_reid_yield import CLASSES
from .bunch_context import box, geometry, FRUITS

MATURE,YOUNG=FRUITS
FLOWER=CLASSES[0]

def quality_index(rows):
    return {(int(r["track_id"]),int(r["frame"])):r for r in rows}

def area(r):
    return (r[2]-r[0])*(r[3]-r[1])

def size(r):
    return math.sqrt(area(r))

def distance(a,b):
    return math.hypot((a[0]+a[2]-b[0]-b[2])/2,(a[1]+a[3]-b[1]-b[3])/2)

def gap(a,b):
    return math.hypot(max(0,a[0]-b[2],b[0]-a[2]),max(0,a[1]-b[3],b[1]-a[3]))

def quality_weighted_vote(preds,members,quality,min_crops,threshold):
    """Use one crop per physical ID/frame, damp repeated temporal evidence.

    Weight sharp/visible/exposed crops by the existing quality score and
    relative crop area within its own local track. This is a visibility proxy,
    not an occlusion detector. Bins cap repeated observations in one interval.
    """
    chosen={}
    audit=[]
    for tid in sorted(members):
        rows=preds[tid]
        metrics=[quality.get((tid,int(r["frame"]))) for r in rows]
        sizes=[size(b) for q in metrics if q is not None and (b:=box(q)) is not None]
        ref=float(np.quantile(sizes,.8)) if sizes else 0.
        for r,q in zip(rows,metrics):
            fr=int(r["frame"])
            if q is not None:
                rect=box(q)
                complete=min(1.,size(rect)/ref) if rect is not None and ref>0 else 1.
                quality_score=max(.05,min(1.,float(q["quality_score"])))
                w=quality_score*max(.25,complete**2)
            else:
                complete=1.;quality_score=.25;w=.25
            entry=dict(track_id=int(tid),frame=fr,quality_score=round(quality_score,6),
                relative_visible_size=round(complete,6),weight=round(w,6),selected=False)
            audit.append(entry)
            if fr not in chosen or w>chosen[fr][0]:
                chosen[fr]=(w,r["prob"],entry)
    frames=sorted(chosen)
    if not frames:raise ValueError("No crops for global vote")
    bins=defaultdict(list)
    for fr in frames:
        bins[min(11,(fr-frames[0])*12//max(1,frames[-1]-frames[0]+1))].append(chosen[fr])
    values=[];weights=[]
    for b in sorted(bins):
        for w,p,entry in bins[b]:
            entry["selected"]=True
            entry["temporal_bin"]=b
            entry["effective_weight"]=round(w/len(bins[b]),6)
            values.append(p);weights.append(w/len(bins[b]))
    p=np.average(np.stack(values),axis=0,weights=weights)
    cls=int(np.argmax(p))
    if len(frames)<min_crops:label,status="uncertain","INSUFFICIENT_CROPS"
    elif float(p[cls])<threshold:label,status="uncertain","LOW_CLASS_CONFIDENCE"
    else:label,status=CLASSES[cls],"CONFIRMED"
    return len(frames),label,status,p,audit

def temporal_size_comparisons(g,by_frame,by_gid,mature,motion):
    """Compare distinct observed target/reference frames under bounded affine motion.
    No assumed depth equivalence: reject long gaps, segment changes, excessive
    scale/rotation, and geometrically distant or overlapping reference boxes.
    """
    from bisect import bisect_left,bisect_right
    from .stable_tracking import project
    references={}
    for fr,frame in by_frame.items():
        refs={h:b for h,b in frame.items() if h in mature and h!=g}
        if len(refs)>=2:references[fr]=refs
    ref_frames=sorted(references)
    candidates=[]
    for fr in sorted(by_gid[g]):
        if g not in by_frame[fr] or fr not in motion:continue
        for k in ref_frames[bisect_left(ref_frames,fr-45):bisect_right(ref_frames,fr+45)]:
            if k==fr or k not in motion or motion[k]["segment"]!=motion[fr]["segment"]:continue
            candidates.append((abs(k-fr),fr,k))
    used_target=set();used_ref=set();samples=[]
    for _,fr,k in sorted(candidates):
        if fr in used_target or k in used_ref:continue
        a=by_frame[fr][g]
        try:
            m=np.asarray(motion[k]["matrix"],float)@np.linalg.inv(np.asarray(motion[fr]["matrix"],float))
            scale=math.sqrt(abs(float(np.linalg.det(m[:2,:2]))))
            angle=abs(math.degrees(math.atan2(m[1,0],m[0,0])))
            if not np.isfinite(m).all() or not .67<=scale<=1.5 or angle>15:continue
            pa=project(a,fr,k,motion)
            if pa is None or not np.isfinite(pa).all() or area(pa)<=0:continue
        except (ValueError,np.linalg.LinAlgError,OverflowError):continue
        refs={h:b for h,b in references[k].items()
              if distance(pa,b)<=4.5*max(size(pa),size(b)) and geometry(pa,b)[2]<=.25}
        if len(refs)<2:continue
        # Require reference fruit to form a compact comparable-scale group.
        pairs=[(i,j) for i,j in combinations(sorted(refs),2)
               if geometry(refs[i],refs[j])[0]<=1.8 and geometry(refs[i],refs[j])[1]>=.65 and geometry(refs[i],refs[j])[2]<=.25]
        if not pairs:continue
        ids=sorted({h for pair in pairs for h in pair})
        ratio=size(a)*scale/median(size(refs[h]) for h in ids)
        samples.append(dict(target_frame=fr,reference_frame=k,relative_size=float(ratio),camera_scale=float(scale),rotation_degrees=float(angle),reference_ids=ids))
        used_target.add(fr);used_ref.add(k)
    return samples


def context_refine(inventory,observed,mapping,quality,width,height,motion=None):
    original={r["global_id"]:dict(r) for r in inventory}
    result={g:dict(r) for g,r in original.items()}
    by_frame=defaultdict(dict)
    by_gid=defaultdict(dict)
    def good(r,rect):
        if rect[0]<=1 or rect[1]<=1 or rect[2]>=width-1 or rect[3]>=height-1:return False
        q=quality.get((int(r["track_id"]),int(r["frame"])))
        return q is not None and float(q["quality_score"])>=.35 and str(q["boundary_clipped"]).lower() in ("0","false")
    for r in observed:
        if str(r["predicted"]).lower()!="false" or int(r["missed_frames"])!=0:continue
        g=mapping.get(int(r["track_id"]));rect=box(r)
        if g in original and rect and good(r,rect):
            fr=int(r["frame"])
            if g not in by_frame[fr] or area(rect)>area(by_frame[fr][g]):
                by_frame[fr][g]=rect;by_gid[g][fr]=rect
    # Reject unusually small boxes relative to nearby observations of the SAME
    # ID. A stable partial occlusion may still remain; no physical size claim.
    for g,frames in by_gid.items():
        ordered=sorted(frames)
        for i,fr in enumerate(ordered):
            candidates=[size(frames[k]) for k in ordered[max(0,i-15):i+16] if abs(k-fr)<=15]
            if size(frames[fr])<.70*float(np.quantile(candidates,.8)):
                by_frame[fr].pop(g,None)
    eligible={g for g,r in original.items() if r["final_class"] in FRUITS and float(r["prob_"+FLOWER])<=.20}
    mature={g for g in eligible if original[g]["final_class"]==MATURE and float(original[g]["prob_"+MATURE])>=.85}
    flowers={g for g,r in original.items() if r["final_class"]==FLOWER and float(r["prob_"+FLOWER])>=.85}
    def stable(samples,limit=.80):
        return len(samples)>=5 and sum(samples)>=limit*len(samples)
    young_candidates={};detail={}
    for g in sorted(eligible):
        comparisons=[];flower_checks=[];anchor_ids=set();flower_ids=set()
        independent_flower=[];flower_distances=[];independent_flower_ids=set();temporal_samples=[]
        for fr in sorted(by_gid[g]):
            frame=by_frame[fr]
            if g not in frame:continue
            a=frame[g]
            if motion is not None:
                visible_flowers={h:b for h,b in frame.items() if h in flowers}
                if visible_flowers:
                    h,b=min(visible_flowers.items(),key=lambda z:geometry(a,z[1])[0])
                    d,_,ov=geometry(a,b)
                    close=d<=1.6 and ov<=.25 and gap(a,b)<=.75*max(size(a),size(b))
                    independent_flower.append(bool(close));flower_distances.append(d)
                    if close:independent_flower_ids.add(h)
            # Co-visible nearby mature references, not absolute pixel size.
            refs={h:b for h,b in frame.items() if h in mature and h!=g
                  and distance(a,b)<=3.*max(size(a),size(b)) and geometry(a,b)[2]<=.25}
            if len(refs)<2:continue
            scale=median(size(b) for b in refs.values())
            ratio=size(a)/scale
            anchor_ids.update(refs)
            comparisons.append((fr,ratio))
            local_flowers={h:b for h,b in frame.items() if h in flowers and gap(a,b)<=.65*scale
                           and all(gap(a,b)+.35*scale<=gap(v,b) for v in refs.values())}
            # Record negative evidence too whenever a confident flower is visible.
            if any(h in flowers for h in frame):
                flower_checks.append(bool(local_flowers))
                flower_ids.update(local_flowers)
        direct_count=len(comparisons)
        if motion is not None and direct_count<5:
            temporal_samples=temporal_size_comparisons(g,by_frame,by_gid,mature,motion)
            if len(temporal_samples)>=5:
                comparisons=[(r["target_frame"],r["relative_size"]) for r in temporal_samples]
                anchor_ids={h for r in temporal_samples for h in r["reference_ids"]}
        ratios=[v for _,v in comparisons]
        med=median(ratios) if ratios else None
        mad=median(abs(v-med) for v in ratios) if ratios else None
        small=stable([v<=.65 for v in ratios]) and med<=.65 and mad<=.12 if ratios else False
        flower_near=stable(flower_checks)
        flower_mad=None
        if motion is not None:
            if flower_distances:
                center=median(flower_distances)
                flower_mad=median(abs(v-center) for v in flower_distances)
            independent_near=stable(independent_flower) and flower_mad is not None and flower_mad<=.25
            # Independent flower evidence is evaluated even without mature refs.
            flower_near=flower_near or independent_near
            if independent_near:flower_ids.update(independent_flower_ids)
        enough=small and flower_near and float(original[g]["prob_"+YOUNG])>=.10
        if enough:young_candidates[g]=True
        detail[g]=dict(global_id=g,relative_size_median=med,relative_size_mad=mad,
            size_comparison_frames=len(ratios),small_fraction=sum(v<=.65 for v in ratios)/len(ratios) if ratios else None,
            flower_comparison_frames=len(flower_checks),flower_near_fraction=sum(flower_checks)/len(flower_checks) if flower_checks else None,
            mature_reference_ids=sorted(anchor_ids),flower_ids=sorted(flower_ids),
            young_context_supported=bool(enough),size_separated=bool(small))
        if motion is not None:detail[g].update(direct_size_frames=direct_count,temporal_size_frames=len(temporal_samples),
            temporal_size_samples=temporal_samples,independent_flower_frames=len(independent_flower),
            independent_flower_near_fraction=sum(independent_flower)/len(independent_flower) if independent_flower else None,
            independent_flower_distance_mad=flower_mad,independent_flower_supported=bool(independent_near),
            independent_flower_ids=sorted(independent_flower_ids),size_source="temporal" if direct_count<5 and len(temporal_samples)>=5 else "direct")
    # Bunch candidate: similar scale, compact geometry and stable joint
    # actual observations. Never let a size-separated/flower-supported
    # candidate be outvoted merely because it is on the same tree.
    evidence=defaultdict(set);total=Counter()
    for fr,frame in by_frame.items():
        ids=sorted(set(frame)&eligible)
        for a,b in combinations(ids,2):
            total[a,b]+=1
            d,r,ov=geometry(frame[a],frame[b])
            if d<=1.8 and r>=.65 and ov<=.25:evidence[a,b].add(fr)
    def edge(a,b):
        key=tuple(sorted((a,b)))
        fs=evidence.get(key,set())
        return fs if len(fs)>=5 and len(fs)>=.8*total[key] else set()
    audit=[]
    for g,r in original.items():
        current=r["final_class"];proposed="";support=[];reason="FLOWER_OR_UNCLASSIFIED_GUARD"
        if g in eligible:
            d=detail[g];reason="MATURITY_EVIDENCE_INSUFFICIENT"
            if g in young_candidates:
                proposed=YOUNG;support=d["mature_reference_ids"]
                reason="SIZE_FLOWER_YOUNG_CONTEXT" if current!=YOUNG else "YOUNG_CONTEXT_AGREES"
            elif d["size_separated"]:
                reason="SIZE_SEPARATED_PRESERVE"
            else:
                neighbors=sorted(h for h in eligible if h!=g and h not in young_candidates
                    and not detail[h]["size_separated"] and edge(g,h))
                counts=Counter(original[h]["final_class"] for h in [g,*neighbors])
                proposed,n=counts.most_common(1)[0]
                if motion is not None and not neighbors:reason="MATURITY_EVIDENCE_INSUFFICIENT"
                elif n*2<=len(neighbors)+1:reason="BUNCH_TIE_PRESERVED"
                elif proposed==current:reason="BUNCH_MAJORITY_AGREES"
                else:
                    anchors=[h for h in neighbors if original[h]["final_class"]==proposed]
                    valid=[(a,b) for a,b in combinations(anchors,2) if len(edge(g,a)&edge(g,b)&edge(a,b))>=5]
                    support=sorted({h for ab in valid for h in ab})
                    reason="SIMILAR_SIZE_BUNCH_CONTEXT" if valid else "BUNCH_NO_JOINT_SUPPORT"
            if reason in ("SIZE_FLOWER_YOUNG_CONTEXT","SIMILAR_SIZE_BUNCH_CONTEXT"):
                result[g].update(final_class=proposed,status="CONFIRMED_CONTEXT",
                    class_confidence=float(r["prob_"+proposed]))
        audit.append(dict(global_id=g,before_class=current,before_status=r["status"],
            after_class=result[g]["final_class"],after_status=result[g]["status"],proposed_class=proposed,
            support_ids="|".join(support),nearby_anchor_ids="|".join(support),reason=reason,bunch_id=""))
    return list(result.values()),audit,list(detail.values())
