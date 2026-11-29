"""Read-only train-split input-size audit for Coconut. No dataset writes or GPU."""
import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from PIL import Image

EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff'}
SIZES = (416, 512, 640, 768, 960, 1088)
CLASSES = ('coconut_flower', 'mature_coconut', 'young_coconut')

def images(path):
    if not path.is_dir():
        raise FileNotFoundError(path)
    found = sorted(p for p in path.rglob('*') if p.is_file() and p.suffix.lower() in EXTS)
    if not found:
        raise ValueError(f'No images: {path}')
    return found

def quantiles(values):
    if not values:
        return None
    a = sorted(values)
    def q(p):
        pos = (len(a)-1)*p
        lo, hi = math.floor(pos), math.ceil(pos)
        return round(a[lo] + (a[hi]-a[lo])*(pos-lo), 2)
    return {name:q(p) for name,p in [('min',0),('p05',.05),('p10',.1),('p25',.25),('median',.5),('p75',.75),('p90',.9),('max',1)]}

def pct(n,d):
    return round(100*n/d,2) if d else None

def dimensions(path):
    with Image.open(path) as im:
        w,h=im.size
        exif=im.getexif().get(274,1)
    if w<=0 or h<=0:
        raise ValueError(f'Invalid image size: {path}')
    return w,h,exif

def geometry(w,h,s):
    r=min(s/w,s/h)
    nw=max(1,min(s,round(w*r)))
    nh=max(1,min(s,round(h*r)))
    return nw,nh

def det_dirs(root):
    for im,lb in [(root/'train'/'images',root/'train'/'labels'),(root/'images'/'train',root/'labels'/'train')]:
        if im.is_dir() and lb.is_dir():
            return im,lb
    raise FileNotFoundError(f'Cannot find train images/labels under {root}')

def audit_det(root):
    im_dir,lb_dir=det_dirs(root)
    paths=images(im_dir); dims=Counter(); original=[]; empty=0; exif_count=0
    by_size={s:defaultdict(list) for s in SIZES}; errors=[]; seen=set()
    for p in paths:
        w,h,o=dimensions(p); dims[(w,h)]+=1; exif_count+=o not in (1,None)
        stem=p.relative_to(im_dir).with_suffix('.txt')
        if stem in seen: errors.append(f'Duplicate label stem: {stem}'); continue
        seen.add(stem)
        lab=lb_dir/stem
        if not lab.is_file(): errors.append(f'Missing: {lab}'); continue
        rows=[r for r in lab.read_text(encoding='utf-8-sig').splitlines() if r.strip()]
        empty+=not rows
        valid=[]
        for i,row in enumerate(rows,1):
            try:
                c,x,y,bw,bh=map(float,row.split())
                if not all(math.isfinite(v) for v in (c,x,y,bw,bh)) or c!=0 or bw<=0 or bh<=0 or any(not 0<=v<=1 for v in (x,y,bw,bh)) or x-bw/2 < -0.001 or y-bh/2 < -0.001 or x+bw/2 > 1.001 or y+bh/2 > 1.001: raise ValueError('invalid one-class box')
                # Clip tiny annotation rounding overflow, not source files.
                bw_px=(min(1,x+bw/2)-max(0,x-bw/2))*w
                bh_px=(min(1,y+bh/2)-max(0,y-bh/2))*h
                if bw_px<=0 or bh_px<=0: raise ValueError('empty clipped box')
                valid.append((bw_px,bh_px)); original.append(min(bw_px,bh_px))
            except ValueError as e: errors.append(f'{lab}:{i}: {e}')
        for s,stats in by_size.items():
            nw,nh=geometry(w,h,s)
            stats['padding_pct'].append(100*(1-nw*nh/s**2))
            for bw,bh in valid:
                a,b=bw*nw/w,bh*nh/h
                stats['short'].append(min(a,b)); stats['area'].append(a*b)
    if errors:
        raise ValueError(f'{len(errors)} label errors; first 15: '+ '\n'.join(errors[:15]))
    if not original: raise ValueError('No valid boxes in train')
    candidates={}
    for s,stats in by_size.items():
        short=stats['short']; area=stats['area']
        candidates[str(s)]={'bbox_short_side_px':quantiles(short),'bbox_area_px2':quantiles(area),'short_side_below_px_pct':{str(t):pct(sum(x<t for x in short),len(short)) for t in (8,16,24,32)},'mean_padding_pct':round(sum(stats['padding_pct'])/len(paths),2)}
    return {'root':str(root),'train_images':len(paths),'train_boxes':len(original),'empty_label_images':empty,'nontrivial_exif_orientation_images':exif_count,'distinct_sizes':len(dims),'top_sizes':[{'width':w,'height':h,'count':n} for (w,h),n in dims.most_common(15)],'original_bbox_short_side_px':quantiles(original),'candidates':candidates}

def audit_cls(root):
    directory=root/'train'
    if not directory.is_dir(): raise FileNotFoundError(directory)
    found=tuple(sorted(p.name for p in directory.iterdir() if p.is_dir()))
    if found!=CLASSES: raise ValueError(f'Unexpected class folders: {found}')
    out={}
    for name in CLASSES:
        paths=images(directory/name); dims=Counter(); short=[]; orientations=0; all_pad={s:[] for s in SIZES}; upscale=Counter()
        for p in paths:
            w,h,o=dimensions(p); dims[(w,h)]+=1; short.append(min(w,h)); orientations+=o not in (1,None)
            for s in SIZES:
                nw,nh=geometry(w,h,s); all_pad[s].append(100*(1-nw*nh/s**2)); upscale[s]+=max(w,h)<s
        out[name]={'images':len(paths),'distinct_sizes':len(dims),'top_sizes':[{'width':w,'height':h,'count':n} for (w,h),n in dims.most_common(10)],'original_short_side_px':quantiles(short),'nontrivial_exif_orientation_images':orientations,'candidates':{str(s):{'mean_padding_pct':round(sum(all_pad[s])/len(paths),2),'upscaled_images_pct':pct(upscale[s],len(paths))} for s in SIZES}}
    return {'root':str(root),'classes':out}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--det',type=Path,default=Path('data/detection/processed/dataset_split_one_class_v4'))
    p.add_argument('--cls',type=Path,default=Path('data/classification/processed/dataset_classification_augmented_v2'))
    args=p.parse_args()
    report={'scope':'train split only; no pixels/labels modified; geometric letterbox simulation, not model metrics','detection':audit_det(args.det),'classification':audit_cls(args.cls)}
    print(json.dumps(report,indent=2,ensure_ascii=False))

if __name__=='__main__': main()
