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

def stable_overlay(rows,motion,max_gap=8,strength=.55,identity=None):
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
            a=(1-strength)*a+strength*np.mean(neighbors,axis=0) if neighbors else a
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
    return sorted(out,key=lambda r:(int(r["frame"]),int(r["track_id"])))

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
