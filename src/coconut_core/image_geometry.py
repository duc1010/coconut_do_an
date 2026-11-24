"""Shared geometry for baseline training and future inference. RGB, Lanczos, pad 114."""
from PIL import Image

PADDING_RGB = (114, 114, 114)


def letterbox_geometry(width, height, size):
    if min(width, height, size) <= 0:
        raise ValueError("Invalid image dimensions")
    ratio = min(size / width, size / height)
    nw = max(1, min(size, round(width * ratio)))
    nh = max(1, min(size, round(height * ratio)))
    return dict(source_width=width, source_height=height, target_size=size,
                scaled_width=nw, scaled_height=nh, pad_left=(size-nw)//2,
                pad_top=(size-nh)//2, scale_x=nw/width, scale_y=nh/height)


def letterbox_image(image, size):
    image = image.convert("RGB")
    g = letterbox_geometry(*image.size, size)
    shape = (g["scaled_width"], g["scaled_height"])
    if image.size != shape:
        image = image.resize(shape, Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (size, size), PADDING_RGB)
    canvas.paste(image, (g["pad_left"], g["pad_top"]))
    return canvas, g


def map_xyxy(box, g, inverse=False):
    """Map one xyxy box; inverse clips padding-only predictions to original bounds."""
    x1,y1,x2,y2 = map(float, box)
    sx,sy,px,py = (g[k] for k in ("scale_x","scale_y","pad_left","pad_top"))
    if inverse:
        w,h = g["source_width"],g["source_height"]
        return [max(0,min(w,(x1-px)/sx)),max(0,min(h,(y1-py)/sy)),
                max(0,min(w,(x2-px)/sx)),max(0,min(h,(y2-py)/sy))]
    return [x1*sx+px,y1*sy+py,x2*sx+px,y2*sy+py]


def transform_yolo_labels(text, g):
    """Convert normalized original labels to the shared square; reject invalid labels."""
    import math
    w,h,s = (g[k] for k in ("source_width","source_height","target_size"))
    lines=[]
    for line in text.splitlines():
        if not line.strip():
            continue
        c,x,y,bw,bh=map(float,line.split())
        if c!=0 or not all(math.isfinite(v) for v in (x,y,bw,bh)) or min(bw,bh)<=0:
            raise ValueError(f"Invalid one-class bbox: {line}")
        x1,y1,x2,y2=(x-bw/2)*w,(y-bh/2)*h,(x+bw/2)*w,(y+bh/2)*h
        if min(x1/w,y1/h)<-0.001 or max(x2/w,y2/h)>1.001:
            raise ValueError(f"Box outside source: {line}")
        x1,y1,x2,y2=map_xyxy((max(0,x1),max(0,y1),min(w,x2),min(h,y2)),g)
        if x2<=x1 or y2<=y1:
            raise ValueError(f"Degenerate box: {line}")
        vals=((x1+x2)/(2*s),(y1+y2)/(2*s),(x2-x1)/s,(y2-y1)/s)
        lines.append("0 "+" ".join(f"{v:.10f}" for v in vals))
    return "\n".join(lines)+("\n" if lines else "")
