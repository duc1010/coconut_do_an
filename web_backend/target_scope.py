"""Optional target-tree keyframes and full-frame default; no tree-membership claim."""
import math
from bisect import bisect_right

def full_frame_scope():
    return [dict(t=float(t),x=0.,y=0.,w=1.,h=1.) for t in (0,1)]

def validate_scope(value):
    if not isinstance(value,list) or not 2<=len(value)<=100:
        raise ValueError("Select 2-100 target regions, including start and end")
    result=[]
    for item in value:
        if not isinstance(item,dict) or set(item)!={"t","x","y","w","h"}:
            raise ValueError("Invalid target region")
        if any(type(v) not in (int,float) or not math.isfinite(v) for v in item.values()):
            raise ValueError("Nonfinite target region")
        r={k:float(v) for k,v in item.items()}
        if not (0<=r["t"]<=1 and 0<=r["x"]<1 and 0<=r["y"]<1 and
                r["w"]>=.02 and r["h"]>=.02 and r["x"]+r["w"]<=1.000001 and r["y"]+r["h"]<=1.000001):
            raise ValueError("Target region outside video")
        result.append(r)
    result.sort(key=lambda r:r["t"])
    if result[0]["t"]!=0 or result[-1]["t"]!=1 or any(a["t"]>=b["t"] for a,b in zip(result,result[1:])):
        raise ValueError("Target regions must include unique start (0) and end (1)")
    return result

def region_at(scope,t):
    i=max(0,min(len(scope)-2,bisect_right([r["t"] for r in scope],t)-1))
    a,b=scope[i:i+2]
    f=max(0.,min(1.,(t-a["t"])/(b["t"]-a["t"])))
    return tuple(a[k]+f*(b[k]-a[k]) for k in ("x","y","w","h"))

def inside_scope(box, region, width, height):
    x,y,w,h=region
    a,b,c,d=box
    x1,y1,x2,y2=x*width,y*height,(x+w)*width,(y+h)*height
    inter=max(0,min(c,x2)-max(a,x1))*max(0,min(d,y2)-max(b,y1))
    area=max(1,(c-a)*(d-b))
    return x1<=(a+c)/2<=x2 and y1<=(b+d)/2<=y2 and inter/area>=.65
