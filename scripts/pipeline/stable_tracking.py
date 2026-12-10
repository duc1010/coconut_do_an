"""V4 conservative offline geometry. Motion estimates are not identity evidence alone."""
from collections import defaultdict
import math
import cv2
import numpy as np

KEYS=("x1","y1","x2","y2")
def box(r): return np.array([float(r[k]) for k in KEYS])
def area(a): return max(0,a[2]-a[0])*max(0,a[3]-a[1])
def intersection(a,b): return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
def iou(a,b): return intersection(a,b)/max(1,area(a)+area(b)-intersection(a,b))
def duplicate(a,b):
    small,large=sorted((area(a),area(b)))
    return iou(a,b)>=.65 or (small/max(large,1)>=.55 and intersection(a,b)/max(small,1)>=.87)

def deduplicate(candidates):
    kept=[]
    for c in sorted(candidates,key=lambda v:-v[1]):
        if not any(duplicate(c[0],k[0]) for k in kept):
            kept.append(c)
    return kept

class CameraMotion:
    """Estimate adjacent global affine motion with forward/backward LK and RANSAC."""
    def __init__(self):
        self.prev=None
        self.cumulative=np.eye(3)
        self.segment=0
        self.records={}
        self.last_affine=None
    def add(self,frame,img):
        h,w=img.shape[:2]
        factor=min(1.,640/max(h,w))
        gray=cv2.resize(cv2.cvtColor(img,cv2.COLOR_BGR2GRAY),(max(1,round(w*factor)),max(1,round(h*factor))),interpolation=cv2.INTER_AREA)
        self.last_affine=None
        if self.prev is not None:
            m=None
            try:
                pts=cv2.goodFeaturesToTrack(self.prev,400,.015,7)
                if pts is not None and len(pts)>=12:
                    nxt,ok,_=cv2.calcOpticalFlowPyrLK(self.prev,gray,pts,None)
                    if nxt is not None and ok is not None:
                        back,ok2,_=cv2.calcOpticalFlowPyrLK(gray,self.prev,nxt,None)
                        if back is not None and ok2 is not None:
                            good=(ok.ravel()>0)&(ok2.ravel()>0)&(np.linalg.norm((pts-back).reshape(-1,2),axis=1)<1.5)
                            if good.sum()>=12:
                                affine,mask=cv2.estimateAffinePartial2D(pts[good],nxt[good],method=cv2.RANSAC,ransacReprojThreshold=2.5)
                                if affine is not None and np.isfinite(affine).all() and mask is not None and mask.mean()>=.60:
                                    scale=np.linalg.norm(affine[:,0])
                                    if .85<=scale<=1.18 and np.linalg.norm(affine[:,2])<.22*max(gray.shape):
                                        m=np.eye(3);m[:2]=affine;m[:2,2]/=factor
            except cv2.error:
                pass
            if m is None:
                self.segment+=1;self.cumulative=np.eye(3)
            else:
                self.cumulative=m@self.cumulative
                self.last_affine=m
        self.records[int(frame)]={"segment":self.segment,"matrix":self.cumulative.tolist()}
        self.prev=gray

def warp(a,m):
    points=np.array([[a[0],a[1],1],[a[0],a[3],1],[a[2],a[1],1],[a[2],a[3],1]])@m.T
    return np.array([points[:,0].min(),points[:,1].min(),points[:,0].max(),points[:,1].max()])

def project(a,fr,to,motion):
    x,y=motion.get(int(fr)),motion.get(int(to))
    if not x or not y or x["segment"]!=y["segment"]:return None
    try:return warp(a,np.array(y["matrix"])@np.linalg.inv(np.array(x["matrix"])))
    except np.linalg.LinAlgError:return None

def plausible(a,b):
    if min(area(a),area(b))<=0:return False
    ratio=min(area(a),area(b))/max(area(a),area(b))
    delta=np.linalg.norm((a[:2]+a[2:]-b[:2]-b[2:])/2)
    return ratio>=.40 and (iou(a,b)>=.20 or delta<=.55*max(math.sqrt(area(a)),math.sqrt(area(b))))

def endpoint_ok(a,b,motion,max_gap=45):
    fr,to=int(a["frame"]),int(b["frame"])
    if not 0<to-fr<=max_gap:return False
    pa=project(box(a),fr,to,motion)
    return pa is not None and plausible(pa,box(b))

def stable_overlay(rows,motion,max_gap=8,strength=.55,identity=None,preserve_observed=False):
    """Smooth confirmed observations and bridge only bounded, consistent endpoints."""
    groups=defaultdict(list)
    for r in rows:groups[(identity or {}).get(int(r["track_id"]),int(r["track_id"]))].append(r)
    out=[]
    for seq in groups.values():
        seq=sorted(seq,key=lambda r:int(r["frame"]))
        smooth=[]
        for i,r in enumerate(seq):
            fr=int(r["frame"]);a=box(r);neighbors=[]
            for q in seq[max(0,i-2):i+3]:
                if q is r or abs(int(q["frame"])-fr)>2:continue
                b=project(box(q),q["frame"],fr,motion)
                if b is not None and plausible(a,b):neighbors.append(b)
            raw=a.copy()
            a=(1-strength)*a+strength*np.mean(neighbors,axis=0) if neighbors else a
            if preserve_observed:
                # Never shrink or shift away from the real detector bbox.
                pad=.05*(raw[2:]-raw[:2])
                a=np.r_[np.maximum(raw[:2]-pad,np.minimum(raw[:2],a[:2])),
                        np.minimum(raw[2:]+pad,np.maximum(raw[2:],a[2:]))]
            smooth.append(dict(r,**dict(zip(KEYS,map(float,a))),overlay_type="OBSERVED"))
        for i,r in enumerate(smooth):
            out.append(r)
            if i+1==len(smooth):continue
            q=smooth[i+1];fr,to=int(r["frame"]),int(q["frame"])
            gap=to-fr-1
            if not 0<gap<=max_gap or not endpoint_ok(r,q,motion,max_gap+1):continue
            for j in range(1,gap+1):
                a=project(box(r),fr,fr+j,motion);b=project(box(q),to,fr+j,motion)
                if a is None or b is None:continue
                t=j/(gap+1);v=(1-t)*a+t*b
                out.append(dict(r,frame=fr+j,time_seconds=(1-t)*float(r["time_seconds"])+t*float(q["time_seconds"]),
                     **dict(zip(KEYS,map(float,v))),predicted=True,missed_frames=j,overlay_type="INTERPOLATED"))
    if preserve_observed:
        out=prioritize_observed(out,identity)
    return sorted(out,key=lambda r:(int(r["frame"]),int(r["track_id"])))

def prioritize_observed(rows,identity=None):
    """Real detections win over generated overlays; never delete real boxes.
    Interpolated boxes are display-only and must not double-cover another
    observed fruit or appear twice under one Global ID.
    """
    by=defaultdict(list)
    for r in rows:by[int(r["frame"])].append(r)
    def gid(r):return (identity or {}).get(int(r["track_id"]),int(r["track_id"]))
    def conflict(a,b):
        x,y=box(a),box(b)
        return (gid(a)==gid(b) or iou(x,y)>=.45 or
                intersection(x,y)/max(1,min(area(x),area(y)))>=.80)
    kept=[]
    for fr,seq in sorted(by.items()):
        real=[r for r in seq if r["overlay_type"]!="INTERPOLATED"]
        chosen=list(real)
        for r in sorted((r for r in seq if r["overlay_type"]=="INTERPOLATED"),
                        key=lambda r:(int(r["missed_frames"]),int(r["track_id"]))):
            if not any(conflict(r,q) for q in chosen):chosen.append(r)
        kept.extend(chosen)
    return kept

def recover_overlay_detections(overlay,accepted,motion,observed,identity,max_gap=20):
    """Recover unassigned real detections for display only inside bounded
    gaps of a known identity; never create a new ID or classification crop.
    """
    by=defaultdict(list)
    for r in accepted:by[int(r["frame"])].append(r)
    real=defaultdict(list)
    for r in overlay:
        if r["overlay_type"]!="INTERPOLATED":real[int(r["frame"])].append(r)
    groups=defaultdict(list)
    for r in observed:
        tid=int(r["track_id"])
        if tid in identity:groups[identity[tid]].append(r)
    proposals=defaultdict(list)
    for gid,seq in groups.items():
        seq.sort(key=lambda r:int(r["frame"]))
        for a,b in zip(seq,seq[1:]):
            fr,to=int(a["frame"]),int(b["frame"])
            if not 1<to-fr<=max_gap+1 or not endpoint_ok(a,b,motion,max_gap+1):continue
            for f in range(fr+1,to):
                x=project(box(a),fr,f,motion);y=project(box(b),to,f,motion)
                if x is None or y is None:continue
                t=(f-fr)/(to-fr)
                pred=(1-t)*x+t*y
                for k,d in enumerate(by[f]):
                    rect=box(d)
                    if any(iou(rect,box(q))>=.35 or
                           intersection(rect,box(q))/max(1,min(area(rect),area(box(q))))>=.75
                           for q in real[f]):continue
                    score=iou(pred,rect)
                    if score>=.50:
                        r=dict(a,frame=f,time_seconds=(1-t)*float(a["time_seconds"])+t*float(b["time_seconds"]),
                            **dict(zip(KEYS,map(float,rect))),predicted=True,missed_frames=f-fr,overlay_type="INTERPOLATED")
                        proposals[f].append((score,gid,k,r))
    recovered=[]
    for f,seq in proposals.items():
        used_g=set();used_d=set()
        for score,gid,k,r in sorted(seq,key=lambda z:-z[0]):
            if gid in used_g or k in used_d:continue
            if any(g!=gid and other_k==k and s>=score-.08 for s,g,other_k,_ in seq):continue
            recovered.append(r);used_g.add(gid);used_d.add(k)
    replacement={(int(r["frame"]),identity[int(r["track_id"])]) for r in recovered}
    out=[r for r in overlay if r["overlay_type"]!="INTERPOLATED" or
         (int(r["frame"]),identity[int(r["track_id"])]) not in replacement]
    return sorted(prioritize_observed(out+recovered,identity),key=lambda r:(int(r["frame"]),int(r["track_id"])))

def filter_tracks(rows,confidence):
    by=defaultdict(list)
    for r in rows:by[int(r["track_id"])].append(r)
    kept=[];audit=[]
    for tid,rs in by.items():
        scores=[confidence.get((int(r["frame"]),tid),0.) for r in rs]
        mean=float(np.mean(scores));ok=len(rs)>=3 and (mean>=.40 or len(rs)>=8)
        audit.append(dict(track_id=tid,observations=len(rs),mean_detection_confidence=mean,decision="KEEP" if ok else "REJECT_SHORT_WEAK"))
        if ok:kept.extend(rs)
    return sorted(kept,key=lambda r:(int(r["frame"]),int(r["track_id"]))),audit

def compensate_kalman(mean,covariance,matrix):
    """Transform xyah position/velocity and uncertainty to the current camera frame.

    Restrict online compensation to near-similarity, small-angle transforms.
    Offline geometry remains available for larger reliable transforms.
    """
    a=np.asarray(matrix,dtype=float)
    linear=a[:2,:2]
    scale=float(np.linalg.norm(linear[:,0]))
    angle=math.atan2(linear[1,0],linear[0,0])
    if not np.isfinite(a).all() or not .90<=scale<=1.12 or abs(angle)>.14:
        return mean,covariance
    mu=np.asarray(mean).copy()
    if mu.shape!=(8,) or np.asarray(covariance).shape!=(8,8):return mean,covariance
    j=np.eye(8);j[:2,:2]=linear;j[4:6,4:6]=linear;j[3,3]=scale;j[7,7]=scale
    mu=j@mu
    mu[:2]+=a[:2,2]
    cov=j@covariance@j.T
    # Inflate position uncertainty slightly because global camera motion is approximate.
    cov[:2,:2]+=np.eye(2)*4.
    return mu,(cov+cov.T)*.5
