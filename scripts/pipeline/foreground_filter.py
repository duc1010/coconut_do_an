"""Auditable V4.3 color/geometry heuristics; not a trained background or tree mask."""
from collections import defaultdict
import math
import cv2
import numpy as np

COLOR_FIELDS=("brown","green","outer_green","outer_earth","area_fraction","aspect","ground_like","artificial_color","detector_short_edge","sharpness","foreground_anchor_edge")

def _fractions(hsv,mask):
    h,s,v=cv2.split(hsv)
    brown=(h>=3)&(h<=26)&(s>=60)&(v>=35)&(v<=225)
    green=(h>=27)&(h<=100)&(s>=38)&(v>=32)
    neutral=(s<45)&(v>=25)&(v<215)
    n=max(1,int(mask.sum()))
    return (float((brown&mask).sum()/n),float((green&mask).sum()/n),
            float(((brown|neutral)&mask).sum()/n))

def box_evidence(image,rect,detector_size=768):
    """Measure real source pixels, before resize/padding or drawing boxes."""
    h,w=image.shape[:2]
    a,b,c,d=rect
    x1,y1=max(0,int(a)),max(0,int(b))
    x2,y2=min(w,math.ceil(c)),min(h,math.ceil(d))
    bw,bh=x2-x1,y2-y1
    if bw<1 or bh<1:raise ValueError("Invalid evidence box")
    crop=image[y1:y2,x1:x2]
    # Measure normalized crop detail before model resizing or letterbox padding.
    crop=cv2.resize(crop,(64,64),interpolation=cv2.INTER_AREA if min(bw,bh)>=64 else cv2.INTER_LINEAR)
    gray=cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY)
    sharpness=float(cv2.Laplacian(gray,cv2.CV_64F)[8:56,8:56].var())
    yy,xx=np.ogrid[:64,:64]
    core=((xx-31.5)/27)**2+((yy-31.5)/27)**2<=1
    hsv=cv2.cvtColor(crop,cv2.COLOR_BGR2HSV)
    brown,green,_=_fractions(hsv,core)
    ch,cs,cv=cv2.split(hsv)
    artificial=(((ch>=105)&(ch<=175))|((ch<=3)|(ch>=176)))&(cs>=100)&(cv>=70)
    artificial_color=float((artificial&core).sum()/max(1,core.sum()))
    # Ring around the box, excluding the object. Never treat padding as image.
    mx,my=max(1,round(bw*.45)),max(1,round(bh*.45))
    l,t,r,bot=max(0,x1-mx),max(0,y1-my),min(w,x2+mx),min(h,y2+my)
    outer=image[t:bot,l:r]
    mask=np.ones(outer.shape[:2],np.uint8)
    mask[y1-t:y2-t,x1-l:x2-l]=0
    outer=cv2.resize(outer,(96,96),interpolation=cv2.INTER_AREA)
    mask=cv2.resize(mask,(96,96),interpolation=cv2.INTER_NEAREST)>0
    _,og,oe=_fractions(cv2.cvtColor(outer,cv2.COLOR_BGR2HSV),mask)
    # Strong bottom/ground-like evidence needs several independent conditions.
    # It is still only a heuristic; a low fruit may satisfy it.
    ground=bool(mask.sum()>=500 and (y1+y2)/2>=.76*h and y2>=.86*h
                and green<=.16 and og<=.10 and oe>=.62)
    return dict(brown=brown,green=green,outer_green=og,outer_earth=oe,
                area_fraction=bw*bh/(w*h),aspect=max(bw/bh,bh/bw),ground_like=ground,artificial_color=artificial_color,
                detector_short_edge=min(bw,bh)*float(detector_size)/max(w,h),sharpness=sharpness,foreground_anchor_edge=0.)

def reject_detection(e,graphics=False,legacy_brown_filter=False):
    if graphics and e.get("artificial_color",0.)>=.30 and e["green"]<=.12:return "GRAPHIC_COLOR_DOMINANT"
    if legacy_brown_filter and e["brown"]>=.65 and e["green"]<=.12:return "BROWN_DOMINANT"
    if e["aspect"]>5.0:return "EXTREME_ASPECT"
    if e["area_fraction"]>.78 or (e["area_fraction"]>.42 and e["green"]<.25):
        return "OVERSIZED_BOX"
    return ""

def summarize_tracks(rows,evidence,legacy_brown_filter=False):
    grouped=defaultdict(list)
    for r in rows:
        key=(int(r["frame"]),int(r["track_id"]))
        if key in evidence:grouped[key[1]].append(evidence[key])
    out={}
    for tid,es in grouped.items():
        n=len(es)
        brown=float(np.median([e["brown"] for e in es]))
        green=float(np.median([e["green"] for e in es]))
        ground=float(np.mean([e["ground_like"] for e in es]))
        brown_votes=float(np.mean([e["brown"]>=.46 and e["green"]<=.16 for e in es]))
        decision="KEEP"
        if legacy_brown_filter and n>=3 and brown_votes>=.67:decision="REJECT_BROWN_TRACK"
        elif n>=3 and ground>=.80:decision="REJECT_GROUND_LIKE_TRACK"
        out[tid]=dict(track_id=tid,observations=n,median_brown=brown,median_green=green,
                      brown_vote_fraction=brown_votes,ground_like_fraction=ground,decision=decision)
    return out

def young_color_conflict(members,audit):
    """Do not promote weak-green, brown-like tracks to confirmed young fruit."""
    for tid in members:
        e=audit.get(int(tid))
        if e and int(e["observations"])>=3 and float(e["median_brown"])>=.28 and float(e["median_green"])<=.16:
            return True
    return False

def can_recover(rect,frame,anchors,motion):
    """Low confidence boxes may continue a recently observed, strong track only."""
    from scripts.pipeline.stable_tracking import project,iou
    matches=[]
    for tid,(last,box,high_hits) in anchors.items():
        if high_hits<3 or not 1<=frame-last<=3:continue
        predicted=project(np.array(box),last,frame,motion)
        if predicted is not None:
            score=iou(rect,predicted)
            if score>=.50:matches.append((score,tid))
    matches.sort(reverse=True)
    return bool(matches and (len(matches)==1 or matches[0][0]-matches[1][0]>=.15))

def foreground_anchor(evidence,confidence_threshold,legacy_brown_filter=False):
    """Largest plausible high-confidence foreground proposal, in detector pixels."""
    return max((e["detector_short_edge"] for e,conf in evidence
                if conf>=max(.65,confidence_threshold) and e["green"]>=.25
                and e["aspect"]<=2.2 and e["area_fraction"]<=.30
                and e["detector_short_edge"]>=80
                and not reject_detection(e,graphics=True,legacy_brown_filter=legacy_brown_filter)),default=0.)

def reject_distant(e,anchor=0.):
    """Conservative close-up mode: apparent scale and blur, not physical depth."""
    short=e["detector_short_edge"]
    if short<24:return "TOO_SMALL_AT_DETECTOR"
    if anchor>=80 and short<=48 and short<=.25*anchor:
        return "SMALL_RELATIVE_TO_FOREGROUND"
    if short<=48 and e["sharpness"]<35:return "SMALL_BLURRY_OBJECT"
    return ""
