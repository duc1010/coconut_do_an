"""Revisit verification: match scene landmarks, then require consistent fruit position.
Not a trained coconut identity model. No appearance-only bypass of motion checks.
"""
from functools import lru_cache
from collections import defaultdict
import cv2
import numpy as np
from scripts.pipeline.stable_tracking import iou,box

def verify_geometry(a,b,m,pa,pb,background_only=False):
    if m is None or len(pa)<24 or not np.isfinite(m).all():return False
    a=np.asarray(a,dtype=float);b=np.asarray(b,dtype=float)
    corners=np.float32([[a[0],a[1]],[a[2],a[1]],[a[2],a[3]],[a[0],a[3]]]).reshape(-1,1,2)
    mapped=cv2.perspectiveTransform(corners,m).reshape(-1,2)
    if not np.isfinite(mapped).all() or not cv2.isContourConvex(mapped.astype(np.float32)):return False
    q=np.r_[mapped.min(axis=0),mapped.max(axis=0)]
    if iou(q,b)<.65:return False
    # Scene landmarks must cover the neighborhood of the fruit as well.
    def near(points,r):
        x,y,X,Y=r;dx=X-x;dy=Y-y
        return ((points[:,0]>=x-dx)&(points[:,0]<=X+dx)&(points[:,1]>=y-dy)&(points[:,1]<=Y+dy))
    local=near(pa,a)&near(pb,b)
    if background_only:
        def outside(points,r):
            x,y,X,Y=r
            return (points[:,0]<x)|(points[:,0]>X)|(points[:,1]<y)|(points[:,1]>Y)
        local &= outside(pa,a)&outside(pb,b)
    if local.sum()<(6 if background_only else 5):return False
    spread=np.ptp(pa[local],axis=0)
    return bool(spread[0]>=.35*(a[2]-a[0]) and spread[1]>=.35*(a[3]-a[1]))

class SceneRevisit:
    def __init__(self,run,tracks,preds,background_only=False):
        from .global_reid_yield import read_csv,frame_sample
        self.run=run
        self.background_only=background_only
        self.byframe=defaultdict(list)
        for tid,seq in tracks.items():
            for row in seq:self.byframe[int(row["frame"])].append(box(row))
        self.ends={tid:(int(seq[0]["frame"]),int(seq[-1]["frame"])) for tid,seq in tracks.items() if seq}
        self.frames={int(r["frame"]):r["image_path"] for r in read_csv(run/"frame_manifest.csv",["frame","image_path"])}
        self.boxes={(tid,int(r["frame"])):box(r) for tid,seq in tracks.items() for r in seq}
        self.samples={tid:[int(r["frame"]) for r in frame_sample(seq,3)] for tid,seq in preds.items()}
        self.orb=cv2.ORB_create(nfeatures=1800,fastThreshold=12)
        self.matcher=cv2.BFMatcher(cv2.NORM_HAMMING)
        self.audit={}
    @lru_cache(maxsize=48)
    def features(self,frame):
        im=cv2.imread(str(self.run/self.frames[frame]),cv2.IMREAD_GRAYSCALE)
        if im is None:return None,None,1.
        h,w=im.shape;scale=min(1.,960/max(h,w))
        if scale<1:im=cv2.resize(im,(round(w*scale),round(h*scale)),interpolation=cv2.INTER_AREA)
        mask=None
        if self.background_only:
            mask=np.full(im.shape,255,dtype=np.uint8)
            for rect in self.byframe.get(frame,[]):
                x,y,X,Y=np.rint(rect*scale).astype(int)
                cv2.rectangle(mask,(max(0,x-3),max(0,y-3)),(min(im.shape[1]-1,X+3),min(im.shape[0]-1,Y+3)),0,-1)
        kp,des=self.orb.detectAndCompute(im,mask)
        return np.float32([k.pt for k in kp]),des,scale
    @lru_cache(maxsize=256)
    def alignment(self,a,b):
        pa,da,sa=self.features(a);pb,db,sb=self.features(b)
        if da is None or db is None or len(da)<24 or len(db)<24:return None
        def ratio(x,y):
            return {m.queryIdx:m.trainIdx for pair in self.matcher.knnMatch(x,y,k=2) if len(pair)==2 for m,n in [pair] if m.distance<.75*n.distance}
        f,r=ratio(da,db),ratio(db,da)
        matches=[(i,j) for i,j in f.items() if r.get(j)==i]
        if len(matches)<24:return None
        x=np.float32([pa[i] for i,j in matches]);y=np.float32([pb[j] for i,j in matches])
        m,mask=cv2.findHomography(x,y,cv2.RANSAC,3.)
        if m is None or mask is None:return None
        keep=mask.ravel().astype(bool)
        if keep.sum()<24 or keep.mean()<.65:return None
        if min(np.ptp(x[keep],axis=0))<35:return None
        return m,x[keep],y[keep],sa,sb
    def __call__(self,i,j,short_link=False):
        key=(i,j)
        if key in self.audit:return self.audit[key]["verified"]
        used_a=set();used_b=set();evidence=[]
        aa,bb=list(self.samples.get(i,[])),list(self.samples.get(j,[]))
        if self.background_only:
            aa=list(dict.fromkeys([*self.ends.get(i,()),*aa]))
            bb=list(dict.fromkeys([*self.ends.get(j,()),*bb]))
        candidates=[(a,b) for a in aa for b in bb]
        if self.background_only:candidates=sorted(candidates,key=lambda ab:abs(ab[0]-ab[1]))[:9]
        required=1 if self.background_only and short_link else 2
        for a,b in candidates:
            if a in used_a or b in used_b or (i,a) not in self.boxes or (j,b) not in self.boxes:continue
            try:
                data=self.alignment(a,b)
                if data is None:continue
                m,x,y,sa,sb=data
                if verify_geometry(self.boxes[i,a]*sa,self.boxes[j,b]*sb,m,x,y,background_only=self.background_only):
                    used_a.add(a);used_b.add(b);evidence.append([a,b])
                    if len(evidence)>=required:break
            except (cv2.error,ValueError,KeyError):continue
        self.audit[key]={"track_id_a":i,"track_id_b":j,"verified":len(evidence)>=required,"matching_frames":evidence,"background_only":self.background_only,"required_matches":required}
        return self.audit[key]["verified"]
