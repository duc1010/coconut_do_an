"""Video-wide apparent fruit size classification under a comparable-distance assumption.

No flower proximity, neighboring-fruit geometry, co-visibility, or bunch vote.
High-confidence mature references are frozen before size decisions. This is
an experimental image-size heuristic, not physical size or a calibrated model.
"""
from collections import defaultdict
from statistics import median
import math
import numpy as np
from .bunch_context import box, FRUITS

MATURE,YOUNG=FRUITS
MIN_FRAMES=5
MIN_REFERENCES=2
REFERENCE_CONFIDENCE=.95
SIZE_RATIO=1.0
SIZE_QUANTILE=.75
MIN_QUALITY=.35

def independent_refine(inventory,observed,mapping,quality,width,height):
    original={r["global_id"]:dict(r) for r in inventory}
    result={g:dict(r) for g,r in original.items()}
    eligible={g for g,r in original.items() if r["final_class"] in FRUITS}
    observations=defaultdict(dict)
    for r in observed:
        if str(r["predicted"]).lower()!="false" or int(r["missed_frames"])!=0:continue
        tid,fr=int(r["track_id"]),int(r["frame"])
        g=mapping.get(tid)
        if g not in eligible:continue
        rect=box(r)
        q=quality.get((tid,fr))
        if rect is None or q is None:continue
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
    refs=sorted(g for g in eligible if stats[g]["size_p75"] is not None
                and original[g]["final_class"]==MATURE
                and float(original[g]["prob_"+MATURE])>=REFERENCE_CONFIDENCE)
    # Equal contribution per reference Global ID, not per video frame.
    reference_size=median(stats[g]["size_p75"] for g in refs) if len(refs)>=MIN_REFERENCES else None
    audit=[];detail=[]
    for g,r in original.items():
        before=r["final_class"];proposed="";support=[];ratio=None
        reason="NON_FRUIT_PRESERVED"
        if g in eligible:
            s=stats[g]["size_p75"]
            if s is None:reason="SIZE_INSUFFICIENT_OBSERVATIONS"
            elif reference_size is None:reason="SIZE_INSUFFICIENT_MATURE_REFERENCES"
            elif g in refs:
                reason="MATURE_REFERENCE_PRESERVED"
            else:
                ratio=s/reference_size
                support=refs[:]
                proposed=YOUNG if ratio<SIZE_RATIO else MATURE
                reason="SIZE_SMALLER_THAN_MATURE_REFERENCE" if proposed==YOUNG else "SIZE_AT_LEAST_MATURE_REFERENCE"
                if proposed!=before:
                    result[g].update(final_class=proposed,status="CONFIRMED_CONTEXT",class_confidence=float(r["prob_"+proposed]))
        audit.append(dict(global_id=g,before_class=before,before_status=r["status"],
            after_class=result[g]["final_class"],after_status=result[g]["status"],
            proposed_class=proposed,support_ids="|".join(support),nearby_anchor_ids="",reason=reason,bunch_id=""))
        if g in eligible:
            detail.append(dict(global_id=g,**stats[g],reference_ids=refs,
                reference_size_p75_median=reference_size,relative_size=ratio,
                size_ratio_threshold=SIZE_RATIO,is_mature_reference=g in refs,
                before_class=before,after_class=result[g]["final_class"],reason=reason,
                observations=[dict(frame=fr,normalized_size=v) for fr,v in sorted(observations[g].items())]))
    return list(result.values()),audit,detail
