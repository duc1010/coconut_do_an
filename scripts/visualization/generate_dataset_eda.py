"""Read-only Coconut dataset EDA. Run from repository root; writes only to --output."""
import argparse, json, csv, random, hashlib
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageOps
from itertools import combinations
from collections import defaultdict
from collections import Counter

P=argparse.ArgumentParser(); P.add_argument('--root',type=Path,default=Path('.')); P.add_argument('--output',type=Path,default=Path('outputs/eda/review3_v2')); P.add_argument('--logs-only',action='store_true'); P.add_argument('--skip-phash',action='store_true',help='Skip perceptual hash screening (not a pass)'); a=P.parse_args()
R=a.root.resolve(); O=(R/a.output).resolve(); 
if O == R or O.is_relative_to(R/'data') or O.is_relative_to(R/'models'): raise ValueError('Choose an output folder outside data and models')
O.mkdir(parents=True,exist_ok=True)
D=R/'data/detection/processed'; C=R/'data/classification/processed'; RAW=R/'data/detection/raw'; V4=D/'dataset_split_one_class_v4'; V3=C/'dataset_classification_augmented_v3'; CLEAN=C/'dataset_classification_cleaned_v3_class_locked'; V2=C/'dataset_classification_augmented_v2'; REP=R/'reports/data_processing'; rng=random.Random(42)
classes=['coconut_flower','mature_coconut','young_coconut']; splits=['train','val','test']; colors=['#287C85','#D59A38','#486D9C']; ext={'.jpg','.jpeg','.png','.bmp','.webp','.tif','.tiff'}; notes=[]
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white','axes.titleweight':'bold','savefig.facecolor':'white'})
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def js(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def report(pattern,filename):
    paths=sorted(p for p in REP.glob(pattern) if 'preview' not in p.name and (p/filename).is_file())
    if not paths: raise FileNotFoundError(f'{pattern}/{filename}')
    return paths[-1]/filename

def save(fig,name,source):
    fig.tight_layout(); fig.savefig(O/(name+'.png'),dpi=300,bbox_inches='tight'); fig.savefig(O/(name+'.svg'),bbox_inches='tight'); plt.close(fig); notes.append({'figure':name,'source':str(source).replace(str(R)+str(Path('/')), '').replace(str(R)+'\\','')})
def bars(name,title,labels,series,source,ylabel='Files'):
    fig,ax=plt.subplots(figsize=(8,4.5)); x=np.arange(len(labels)); w=.76/len(series)
    for i,(k,v) in enumerate(series.items()):
        b=ax.bar(x+(i-(len(series)-1)/2)*w,v,w,label=k,color=colors[i%len(colors)]); ax.bar_label(b,fmt='%.0f',padding=3,fontsize=8)
    ax.set_xticks(x,labels); ax.set_ylabel(ylabel); ax.set_title(title); ax.margins(y=.19); ax.legend(frameon=False); save(fig,name,source)
def hist(name,title,vals,xlabel,source,lines=(),log=False):
    v=np.asarray(vals,dtype=float); v=v[np.isfinite(v)]; fig,ax=plt.subplots(figsize=(7,4.5)); ax.hist(v,bins=45,color=colors[0]);
    for t in lines:ax.axvline(t,color=colors[1],linestyle='--',label=f'Threshold: {t:g}')
    if lines:ax.legend(frameon=False)
    if log:ax.set_yscale('log')
    ax.set(xlabel=xlabel,ylabel='Frequency',title=title); save(fig,name,source)
def files(p):return sorted(f for f in p.iterdir() if f.is_file() and f.suffix.lower() in ext) if p.is_dir() else []
def pair_gallery(name,title,pairs,source):
    pairs=[(x,y,l,r) for x,y,l,r in pairs if x.is_file() and y.is_file()][:4]
    if not pairs:notes.append({'skipped':name,'reason':'No matching image pairs on disk'});return
    fig,ax=plt.subplots(len(pairs),2,figsize=(7,3*len(pairs)),squeeze=False)
    for i,(x,y,l,r) in enumerate(pairs):
        for j,(p,t) in enumerate([(x,l),(y,r)]):
            with Image.open(p) as im: im.thumbnail((850,850)); ax[i,j].imshow(im.convert('RGB'))
            ax[i,j].set_title(t,fontsize=9);ax[i,j].axis('off')
    fig.suptitle(title);save(fig,name,source)
def attempt(label,fn):
    try:fn()
    except (OSError,ValueError,KeyError,IndexError,TypeError,ImportError) as e:notes.append({'skipped':label,'reason':str(e)});print(f'SKIP {label}: {e}')

def raw_charts():
    p=REP/'01_statistics/class_statistics_before.csv'; q=read(p); bars('01_raw_classes','Raw five-field annotation distribution',['Harvest-ready','Young','Flower'],{'Box-format rows':[int(x['bbox_rows']) for x in q]},p,'Annotation rows')
    p=REP/'01_statistics/image_statistics_before.csv'; q=read(p);hist('02_raw_objects','Raw annotation rows per image',[int(x['bbox_rows']) for x in q],'Five-field rows per image',p)
    p=REP/'02_quality_assessment/image_quality_metrics.csv'; q=read(p)
    hist('03_raw_blur','Raw image sharpness',[float(x['laplacian_variance']) for x in q],'Variance of Laplacian',p,[20],True)
    hist('04_raw_brightness','Raw image luminance',[float(x['mean_luminance']) for x in q],'Mean luminance',p,[55,205]); counts=Counter((x['width'],x['height']) for x in q); top=counts.most_common(10); fig,ax=plt.subplots(figsize=(8,5)); b=ax.barh([f'{w} × {h}' for (w,h),n in top],[n for _,n in top],color=colors[0]); ax.invert_yaxis(); ax.bar_label(b,padding=4); ax.margins(x=.18); ax.set(xlabel='Images',title='Most frequent raw image resolutions'); save(fig,'05_raw_resolutions',p); 

def historical():
    p=report('04_cleaning_*','class_before_after.csv'); q=read(p)
    # Confirmed historical counts from Chapter IV, verified against B4 log separately.
    bars('06_b4_cleaning','B4 valid annotations before and after cleaning',['Harvest-ready','Young','Flower'],{'Before':[int(x['boxes_before']) for x in q],'After':[int(x['boxes_after']) for x in q]},p,'Valid boxes')
    p=report('08_merge_one_class_*','per_bbox_mapping.csv'); q=read(p); coords=np.array([[float(v) for v in x['coords_unchanged'].split()] for x in q]); x,y,w,h=coords.T
    fig,ax=plt.subplots(figsize=(6,5)); m=ax.hexbin(x,y,gridsize=35,mincnt=1,cmap='viridis'); fig.colorbar(m,ax=ax,label='Boxes'); ax.set(xlim=(0,1),ylim=(1,0),xlabel='Normalized x center',ylabel='Normalized y center',title='B8 bounding-box center density'); save(fig,'07_b8_center_density',p)
    fig,ax=plt.subplots(figsize=(6,5)); m=ax.hexbin(w,h,gridsize=40,mincnt=1,cmap='viridis'); fig.colorbar(m,ax=ax,label='Boxes');ax.set(xlabel='Normalized width',ylabel='Normalized height',title='B8 bounding-box geometry');save(fig,'08_b8_wh',p)
    hist('09_b8_area','B8 bounding-box area',w*h,'Normalized box area',p,log=True)
    p=report('13_final_audit_full_*','detection_statistics.csv'); q=[x for x in read(p) if x['dataset']=='new']; bars('10_b13_detection_splits','B13 Detection partitions',[x['split'].upper() for x in q],{'Images':[int(x['images']) for x in q]},p);bars('11_b13_detection_boxes','B13 Detection annotations',[x['split'].upper() for x in q],{'Boxes':[int(x['boxes']) for x in q]},p,'Boxes')

def classification():
    p=V3/'augmentation_summary.json'; q=js(p); labels=['Flower','Harvest-ready','Young']; before=[q['before']['train'][c] for c in classes];after=[q['after']['train'][c] for c in classes]
    old=report('13_final_audit_full_*','classification_statistics.csv'); lookup={x['class']:int(x['images']) for x in read(old) if x['dataset']=='new' and x['split']=='train'};bars('12_v3_train_comparison','Classification training composition',labels,{'V2':[lookup[c] for c in classes],'Cleaned V3':before,'Augmented V3':after},[str(old),str(p)])
    bars('13_v3_split_classes','V3 class distribution by partition',labels,{s.upper():[q['after'][s][c] for c in classes] for s in splits},p)
    p=R/'outputs/classification_audit_v3/blur_threshold_comparison.csv'; q=read(p); thresholds=sorted({float(x['blur']) for x in q}); totals={k:[sum(int(x[k]) for x in q if float(x['blur'])==t) for t in thresholds] for k in ('keep','relabel','quarantine')};bars('14_blur_suggestions','V3 preliminary audit: suggested actions',[str(t) for t in thresholds],totals,p)
    p=R/'outputs/classification_audit_v3_blur10/all_predictions.csv'; q=read(p);hist('15_v2_crop_blur','V2 crop sharpness (preliminary V3 scan)',[float(x['blur_score']) for x in q if x['blur_score'] and not x['error']],'Recorded blur score',p,[10,35],True)
    p=R/'outputs/eda/input_size/thong_ke_input_size.csv'; q=read(p);fig,ax=plt.subplots(figsize=(7,4.5));
    for v in [8,16,24,32]:ax.plot([int(x['size']) for x in q],[float(x[f'bbox_lt{v}_pct']) for x in q],marker='o',label=f'< {v} px')
    ax.set(xlabel='Input size (pixels)',ylabel='Boxes (%)',title='Historical input-size analysis');ax.legend(frameon=False);save(fig,'16_input_size',p)

def actual():
    if not V4.is_dir() or not (V4/'train/images').is_dir():raise FileNotFoundError('Detection V4 images not available')
    allcoords=[]; per=[]; stats={}; invalid=[]
    for s in splits:
        imgs=files(V4/s/'images'); labs=V4/s/'labels'; count=0; neg=0; missing=0
        for im in imgs:
            p=labs/(im.stem+'.txt'); n=0
            if not p.exists():missing+=1;continue
            for line in p.read_text(encoding='utf-8-sig').splitlines():
                if not line.strip():continue
                try:
                    cl,x,y,w,h=map(float,line.split()); assert cl==0 and np.isfinite([x,y,w,h]).all() and 0<w<=1 and 0<h<=1 and 0<=x<=1 and 0<=y<=1 and x-w/2>=-1e-6 and x+w/2<=1+1e-6 and y-h/2>=-1e-6 and y+h/2<=1+1e-6
                except (ValueError,AssertionError):invalid.append([s,im.name,line]);continue
                allcoords.append([x,y,w,h]);n+=1
            if not p.read_text(encoding='utf-8-sig').strip():neg+=1
            per.append(n); count+=n
        stats[s]={'images':len(imgs),'valid_boxes':count,'negative_images':neg,'missing_labels':missing}
    (O/'detection_v4_live_counts.json').write_text(json.dumps({'splits':stats,'invalid_rows':invalid},indent=2))
    x,y,w,h=np.array(allcoords).T;hist('17_v4_area','Detection V4: normalized bounding-box area',w*h,'Normalized area',V4,log=True);hist('18_v4_objects','Detection V4: valid objects per labeled image',per,'Valid boxes per image',V4)
    for name,u,v,xl,yl in [('19_v4_centers',x,y,'Normalized x center','Normalized y center'),('20_v4_wh',w,h,'Normalized width','Normalized height')]:
        fig,ax=plt.subplots(figsize=(6,5));m=ax.hexbin(u,v,gridsize=40,mincnt=1,cmap='viridis');fig.colorbar(m,ax=ax,label='Boxes');ax.set(xlabel=xl,ylabel=yl,title='Detection V4 bounding-box distribution');
        if 'centers' in name:ax.invert_yaxis()
        save(fig,name,V4)

def compare_live():
    def inv(p):return {s:{c:len(files(p/s/c)) for c in classes} for s in splits}
    for p in [V2,CLEAN,V3]:
        if not (p/'train').is_dir():raise FileNotFoundError(p)
    out={p.name:inv(p) for p in [V2,CLEAN,V3]};
    def dig(p):return {f.relative_to(p).as_posix():hashlib.sha256(f.read_bytes()).hexdigest() for s in ['val','test'] for c in classes for f in files(p/s/c)}
    old,new=dig(V2),dig(V3);out['v2_v3_evaluation_comparison']={'same_relative_paths_and_bytes':old==new,'missing_paths':sorted(old.keys()-new.keys()),'added_paths':sorted(new.keys()-old.keys()),'changed_bytes':[k for k in sorted(old.keys()&new.keys()) if old[k]!=new[k]]};(O/'classification_live_counts_and_eval_identity.json').write_text(json.dumps(out,indent=2));

# V2: independent figure functions and read-only audits.
def grid_show(ax, im, title):
    ax.imshow(im); ax.set_title(title,fontsize=9); ax.axis('off')

def image_rgb(p):
    with Image.open(p) as im: return im.convert('RGB')

def display_copy(im, limit=900):
    im=im.copy(); im.thumbnail((limit,limit)); return im

def draw_yolo(im, label):
    im=display_copy(im); W,H=im.size; draw=ImageDraw.Draw(im)
    for row in label.read_text(encoding='utf-8-sig').splitlines():
        if not row.strip():continue
        c,x,y,w,h=map(float,row.split()); draw.rectangle(((x-w/2)*W,(y-h/2)*H,(x+w/2)*W,(y+h/2)*H),outline=['#ffcf33','#33e4ff','#ff79ae'][int(c)%3],width=3)
    return im

def class_gallery():
    import cv2
    fig,ax=plt.subplots(3,6,figsize=(12,7),squeeze=False)
    selected=[]
    for i,c in enumerate(classes):
        pool=files(V3/'train'/c)
        if len(pool)<6:raise ValueError(f'Insufficient examples: {c}')
        sample=rng.sample(pool,min(96,len(pool))); scores=[]
        for p in sample:
            im=display_copy(image_rgb(p),512); gray=cv2.cvtColor(np.asarray(im),cv2.COLOR_RGB2GRAY)
            scores.append((float(cv2.Laplacian(gray,cv2.CV_64F).var()),p))
        scores.sort(); chosen=scores[-3:]+scores[:3]
        for j,(score,p) in enumerate(chosen):
            grid_show(ax[i,j],display_copy(image_rgb(p),550),f'{"Higher" if j<3 else "Lower"} sharpness\n{score:.1f}')
            selected.append({'class':c,'path':p.relative_to(V3).as_posix(),'sample_sharpness':score})
        ax[i,0].text(-.12,.5,c.replace('_',' '),rotation=90,transform=ax[i,0].transAxes,ha='center',va='center',fontsize=10)
    fig.suptitle('V3 training examples: higher vs lower sharpness within a seeded sample\nIllustrative selection; not a label-quality decision')
    save(fig,'21_v3_class_samples',V3); (O/'class_gallery_selection.json').write_text(json.dumps(selected,indent=2))

def cls_aug():
    p=V3/'augmentation_manifest.csv'; q=read(p); pairs=[]
    for c in classes:
        rows=[x for x in q if x['class']==c]; rng.shuffle(rows)
        good=[x for x in rows if (CLEAN/x['source_train_image']).is_file() and (V3/x['generated_train_image']).is_file()]
        for x in good[:2]:
            t=json.loads(x['transform']); crop=t.get('crop_xyxy','?')
            desc=f"Flip: {t.get('flip_horizontal','?')} | Brightness: {t.get('brightness','?')}\nContrast: {t.get('contrast','?')} | Crop: {crop}"
            pairs.append((CLEAN/x['source_train_image'],V3/x['generated_train_image'],c.replace('_',' ')+' — source',desc))
    pair_gallery('22_v3_augmentation','Classification V3: recorded transforms',pairs,p)

def det_aug():
    p=report('07_augmentation_*','augmentation_log.csv'); q=read(p); rng.shuffle(q); selected=[]
    for x in q:
        src=D/'dataset_split/train'; dst=D/'dataset_split_augmented_v3/train'; a=src/'images'/x['source_image']; b=dst/'images'/x['new_image']; la=src/'labels'/(a.stem+'.txt'); lb=dst/'labels'/x['new_label']
        if all(f.is_file() for f in (a,b,la,lb)): selected.append((x,a,b,la,lb))
        if len(selected)==4:break
    if not selected:raise FileNotFoundError('B7 matching pairs and labels')
    fig,ax=plt.subplots(len(selected),2,figsize=(9,3.7*len(selected)),squeeze=False)
    for i,(x,a,b,la,lb) in enumerate(selected):
        grid_show(ax[i,0],draw_yolo(image_rgb(a),la),'Source | boxes: '+x['bbox_before'])
        grid_show(ax[i,1],draw_yolo(image_rgb(b),lb),f"{x['augmentation_method']} | boxes: {x['bbox_after']}\nFlip {x['flip_lr']} | rotation {x['rotation_deg']}° | zoom {x['zoom_scale']}\nBrightness {x['brightness']} | contrast {x['contrast']}")
    fig.suptitle('B7: source and augmented annotations\nYellow: mature | Cyan: young | Pink: flower');save(fig,'23_b7_augmentation',p)

def duplicate_gallery():
    p=REP/'02_quality_assessment/near_duplicate_candidates.csv';q=read(p);pair_gallery('24_b2_duplicate_candidates','B2: pHash candidates (not confirmation)',[(RAW/'images'/x['image_a'],RAW/'images'/x['image_b'],'Candidate A','Candidate B | distance '+x['distance']) for x in q],p)

def xyxy(row):
    _,x,y,w,h=map(float,row.split());return np.array([x-w/2,y-h/2,x+w/2,y+h/2])

def correction_gallery():
    from matplotlib.patches import Rectangle
    p=report('04_cleaning_*','bbox_changes.csv');q=[x for x in read(p) if x['action']=='FIX_BBOX' and (RAW/'images'/x['image']).is_file()];q.sort(key=lambda x:float(np.max(np.abs(xyxy(x['old_annotation'])-xyxy(x['new_annotation'])))),reverse=True)
    q=q[:4]
    if not q:raise FileNotFoundError('B4 correction images')
    fig,ax=plt.subplots(len(q),2,figsize=(9,3.6*len(q)),squeeze=False)
    for i,x in enumerate(q):
        im=display_copy(image_rgb(RAW/'images'/x['image']),1000); W,H=im.size; old=xyxy(x['old_annotation']);new=xyxy(x['new_annotation']); delta=float(np.max(np.abs(old-new)))
        for j,(box,col) in enumerate([(old,'#e33b38'),(new,'#20a35b')]):
            a=ax[i,j];a.imshow(im,extent=(0,1,1,0));x1,y1,x2,y2=box;a.add_patch(Rectangle((x1,y1),x2-x1,y2-y1,fill=False,edgecolor=col,linewidth=2,clip_on=False));
            # Same visible ROI and axis scaling for both panels.
            l,t=np.minimum(old[:2],new[:2]);r,b=np.maximum(old[2:],new[2:]);pad=max(.025,(r-l)*.2,(b-t)*.2);a.set_xlim(max(-.06,l-pad),min(1.06,r+pad));a.set_ylim(min(1.06,b+pad),max(-.06,t-pad));a.axis('off');a.set_title(f'{"Before (red)" if j==0 else "After (green)"} | max edge change {delta:.2g}\n{x["b3_cases"]}',fontsize=9)
    fig.suptitle('B4: largest recorded coordinate corrections\nSmall changes may be visually imperceptible');save(fig,'25_b4_annotation_correction',p)

def roi_gallery():
    from matplotlib.patches import Rectangle
    p=report('09_classification_crops_*','crop_manifest.csv');q=read(p);rng.shuffle(q); chosen=[]
    for x in q:
        src=D/'dataset_split'/x['split']/'images'/Path(x['source_image'].replace('\\','/')).name; dst=C/'dataset_crops_from_b5b6'/x['split']/x['class_name']/x['crop_file']
        if src.is_file() and dst.is_file(): chosen.append((x,src,dst))
        if len(chosen)==3:break
    if not chosen:raise FileNotFoundError('B9 source/crop pairs')
    fig,ax=plt.subplots(len(chosen),4,figsize=(14,3.8*len(chosen)),squeeze=False)
    for i,(x,src,dst) in enumerate(chosen):
        im=image_rgb(src);W,H=im.size; l,t,r,b=[int(x[k]) for k in ['crop_left','crop_top','crop_right','crop_bottom']]; cx,cy,w,h=[float(x[k]) for k in ['x','y','w','h']]
        for j in (0,1):
            a=ax[i,j];a.imshow(display_copy(im),extent=(0,W,H,0));a.add_patch(Rectangle(((cx-w/2)*W,(cy-h/2)*H),w*W,h*H,fill=False,edgecolor='#ff4040',linewidth=1.8));
            if j:a.add_patch(Rectangle((l,t),r-l,b-t,fill=False,edgecolor='#39de6a',linewidth=2));
            a.set_xlim(min(0,l),max(W,r));a.set_ylim(max(H,b),min(0,t));a.set_title(['Original bbox','Context square (1.2×)'][j]);a.axis('off')
        patch=Image.new('RGB',(r-l,b-t),(114,114,114));a1,b1,c1,d1=max(0,l),max(0,t),min(W,r),min(H,b)
        if c1>a1 and d1>b1:patch.paste(im.crop((a1,b1,c1,d1)),(a1-l,b1-t))
        grid_show(ax[i,2],display_copy(patch),'Square crop + padding\n(reconstructed from manifest)'); grid_show(ax[i,3],display_copy(image_rgb(dst)),'Exported ROI\n'+x['class_name'].replace('_',' '))
    fig.suptitle('B9 contextual ROI production: original → expanded square → padded crop → exported ROI');save(fig,'26_b9_roi',p)

def source_chart():
    # Source counts are team acquisition records documented in Chapter IV Table IV.2.
    fig,ax=plt.subplots(figsize=(7,4));b=ax.barh(['Team field collection','Roboflow public subset'],[742,472],color=[colors[0],colors[2]]);ax.invert_yaxis();ax.bar_label(b,labels=['742 (61.12%)','472 (38.88%)'],padding=5);ax.margins(x=.35);ax.set(xlabel='Raw images',title='Raw data provenance (1,214 images)');fig.text(.5,.015,'Source: Chapter IV, Table IV.2 (13 Nov 2026); team collection record',ha='center',fontsize=8);save(fig,'27_data_sources','Chapter IV Table IV.2 (13 Nov 2026); not a per-file provenance audit')

def evolution_data():
    p=report('04_cleaning_*','summary.json'); v=js(p); a7=report('07_augmentation_*','split_summary_before_after.csv'); q=read(a7); d13=report('13_final_audit_full_*','detection_statistics.csv'); d=[x for x in read(d13) if x['dataset']=='new']; b11=report('11_classification_augmentation_*','class_before_after.csv'); c=read(b11); b13=report('13_duplicates_removed_*','split_class_before_after.csv'); k=read(b13); v3=js(V3/'augmentation_summary.json')
    di=[v['raw_image_count'],v['planned_clean_image_count'],sum(int(x['images_after']) for x in q),sum(int(x['images']) for x in d)]; db=[v['raw_valid_yolo_bbox_count'],v['planned_clean_bbox_count'],sum(int(x['boxes_after']) for x in q),sum(int(x['valid_boxes']) for x in d)]; cl=[v['planned_clean_bbox_count'],sum(int(x['before']) for x in c),sum(int(x['after']) for x in c),sum(int(x['before']) for x in k),sum(int(x['after']) for x in k),sum(sum(v3['after'][s].values()) for s in splits)]
    return di,db,cl,[p,a7,d13,b11,b13,V3/'augmentation_summary.json']

def pipeline():
    di,db,cl,src=evolution_data(); fig,ax=plt.subplots(figsize=(12,8));ax.axis('off');ax.set(xlim=(0,1),ylim=(0,1));
    def node(x,y,t,c):ax.text(x,y,t,ha='center',va='center',fontsize=10,bbox=dict(boxstyle='round,pad=.65',fc=c,ec='#4b5563'))
    def edge(a,b):ax.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle='->',color='#64748b',lw=1.4))
    node(.5,.94,f'B0–B1 | RAW\n{di[0]:,} images | 3 semantic labels','#edf2f7');node(.5,.77,f'B2–B6 | Audit, clean, group-aware split\n{di[1]:,} images / {db[1]:,} boxes','#edf2f7');edge((.5,.89),(.5,.82));
    node(.25,.57,f'B7–B8 | Train augmentation + one-class mapping\n{di[2]:,} images / {db[2]:,} boxes','#e0f2f1');node(.75,.57,f'B9–B11 | ROI, review, train augmentation\n{cl[2]:,} crops','#e8eef8');edge((.42,.72),(.25,.63));edge((.58,.72),(.75,.63));
    node(.25,.37,f'B12–B13 | Video supplement + audit\nDetection V4: {di[3]:,} images / {db[3]:,} boxes','#e0f2f1');node(.75,.37,f'B12–B13 | Video supplement + duplicate removal\nClassification V2: {cl[4]:,} crops','#e8eef8');edge((.25,.51),(.25,.43));edge((.75,.51),(.75,.43));
    node(.75,.16,f'Classification V3 | Data revision + train augmentation\n{cl[5]:,} crops; evaluation content audited separately','#e8eef8');edge((.75,.31),(.75,.22));ax.text(.5,.045,'Counts refer to files or annotations, not independent physical fruits.',ha='center',fontsize=9);save(fig,'28_data_pipeline',[str(x) for x in src])

def evolution():
    di,db,cl,src=evolution_data();fig,axes=plt.subplots(3,1,figsize=(10,10));
    for ax,vals,labels,title in [(axes[0],di,['RAW','B4–B6','B7–B8','B12–B13'],'Detection images'),(axes[1],db,['RAW','B4–B6','B7–B8','B12–B13'],'Detection valid boxes'),(axes[2],cl,['B9 crop','B10 review','B11 aug','B12 add','B13 remove','V3 final'],'Classification crops')]:
        b=ax.bar(labels,vals,color=colors[0]);ax.bar_label(b,fmt='%.0f',padding=4);ax.margins(y=.20);ax.set_title(title);ax.set_ylabel('Count')
    fig.suptitle('Dataset evolution by processing stage');save(fig,'29_dataset_evolution',[str(x) for x in src])

def b7_classes():
    p=report('07_augmentation_*','class_before_after.csv'); q=sorted([x for x in read(p) if x['split']=='train'],key=lambda x:int(x['class_id']));bars('30_b7_train_classes','B7: original semantic annotations in TRAIN',['Harvest-ready','Young','Flower'],{'Before':[int(x['boxes_before']) for x in q],'After':[int(x['boxes_after']) for x in q]},p,'Boxes')

def b11_classes():
    p=report('11_classification_augmentation_*','class_before_after.csv');q={x['class_name']:x for x in read(p) if x['split']=='train'};order=['mature_coconut','young_coconut','coconut_flower'];bars('31_b11_train_classes','B11: classification training augmentation',['Harvest-ready','Young','Flower'],{k:[int(q[c][v]) for c in order] for k,v in [('Before','before'),('After','after')]},p,'Crops')

def write_csv(path,fields,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def phash(p):
    # Same grayscale, resize, DCT and median convention as B13.
    import cv2
    with Image.open(p) as im:arr=np.asarray(ImageOps.exif_transpose(im).convert('RGB'))
    gray=cv2.cvtColor(arr,cv2.COLOR_RGB2GRAY); v=cv2.dct(cv2.resize(gray,(32,32),interpolation=cv2.INTER_AREA).astype(np.float32))[:8,:8].ravel();h=0
    for bit in v>np.median(v[1:]):h=(h<<1)|int(bit)
    return h

BITCOUNT=np.array([i.bit_count() for i in range(256)],dtype=np.uint8)
def hamming_array(x):
    if hasattr(np,'bitwise_count'):return np.bitwise_count(x)
    return BITCOUNT[x.view(np.uint8).reshape(-1,8)].sum(axis=1)

def dataset_audit(root,tag,classification=True):
    if not a.skip_phash:
        import cv2
        cv2.setNumThreads(1)
    entries=[];errors=[];by={}; rel_to_split={}
    for s in splits:
        paths=[]
        for d in ([root/s/c for c in classes] if classification else [root/s/'images']):
            if not d.is_dir():raise FileNotFoundError(d)
            paths.extend(files(d))
        if not paths:raise ValueError(f'Empty split: {root}/{s}')
        rows=[]
        for i,p in enumerate(paths):
            rel=p.relative_to(root).as_posix(); rel_to_split[rel]=s
            row={'split':s,'class':p.parent.name if classification else 'coconut_object','path':rel,'sha256':'','phash64':''}
            try:row['sha256']=sha(p)
            except OSError as e:errors.append({'path':rel,'operation':'SHA256','error':str(e)})
            if not a.skip_phash:
                try:row['phash64']=f'{phash(p):016x}'
                except (OSError,ValueError,RuntimeError,cv2.error) as e:errors.append({'path':rel,'operation':'pHash','error':str(e)})
            rows.append(row)
            if (i+1)%1000==0:print(f'{tag} {s}: {i+1}/{len(paths)} hashed',flush=True)
        by[s]=rows; entries.extend(rows);print(f'{tag} {s}: {len(rows)} files inventoried',flush=True)
    write_csv(O/f'{tag}_hash_manifest.csv',['split','class','path','sha256','phash64'],entries)
    write_csv(O/f'{tag}_hash_errors.csv',['path','operation','error'],errors)
    out={'dataset':root.name,'phash_method':'B13 OpenCV 64-bit DCT pHash, Hamming <= 4','phash_skipped':a.skip_phash,'errors':len(errors),'splits':{},'cross_split':[]}
    sha_groups={}
    for s,rows in by.items():
        m=defaultdict(list)
        for x in rows:
            if x['sha256']:m[x['sha256']].append(x['path'])
        sha_groups[s]=m;out['splits'][s]={'files':len(rows),'sha256_hashed':sum(len(v) for v in m.values()),'unique_sha256':len(m),'within_split_duplicate_files':sum(len(v)-1 for v in m.values()),'phash_hashed':sum(bool(x['phash64']) for x in rows)}
    exact=[]
    with (O/f'{tag}_phash_candidates.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f);writer.writerow(['split_a','split_b','path_a','path_b','hamming_distance','same_sha256'])
        for s,t in combinations(splits,2):
            common=sha_groups[s].keys()&sha_groups[t].keys()
            for h in sorted(common):
                for u in sha_groups[s][h]:
                    for v in sha_groups[t][h]:exact.append({'split_a':s,'split_b':t,'path_a':u,'path_b':v,'sha256':h})
            count=0; nonexact=0
            if not a.skip_phash:
                left=[x for x in by[s] if x['phash64']]; right=[x for x in by[t] if x['phash64']]; arr=np.array([int(x['phash64'],16) for x in right],dtype=np.uint64)
                for x in left:
                    dist=hamming_array(arr ^ np.uint64(int(x['phash64'],16)))
                    for j in np.flatnonzero(dist<=4):
                        y=right[int(j)]; same=bool(x['sha256']) and x['sha256']==y['sha256'];writer.writerow([s,t,x['path'],y['path'],int(dist[j]),same]);count+=1;nonexact+=int(not same)
            out['cross_split'].append({'pair':f'{s}-{t}','shared_sha256':len(common),'phash_candidate_pairs':None if a.skip_phash else count,'nonexact_phash_candidate_pairs':None if a.skip_phash else nonexact})
    write_csv(O/f'{tag}_exact_cross_split.csv',['split_a','split_b','path_a','path_b','sha256'],exact)
    out['exact_status']='INCOMPLETE' if any(x['operation']=='SHA256' for x in errors) else ('MATCHES_FOUND' if exact or any(x['within_split_duplicate_files'] for x in out['splits'].values()) else 'NO_EXACT_MATCHES')
    out['phash_status']='NOT_RUN' if a.skip_phash else ('INCOMPLETE' if any(x['operation']=='pHash' for x in errors) else ('REVIEW_CANDIDATES' if any(x['phash_candidate_pairs'] for x in out['cross_split']) else 'NO_CANDIDATES_AT_THRESHOLD'))
    if classification:
        prov=R/'outputs/classification_v3_provenance.csv'; groups=defaultdict(set); mapped={}; conflicts=set()
        if prov.is_file():
            for row in read(prov):
                k=row['relative_path'].replace('\\','/');g=row['group_id'].strip()
                if k in rel_to_split and g:
                    if k in mapped and mapped[k]!=g:conflicts.add(k)
                    mapped[k]=g
            # Generated files inherit their recorded source group only when the source path is known.
            mp=root/'augmentation_manifest.csv'
            if mp.is_file():
                for row in read(mp):
                    x=row['source_train_image'].replace('\\','/'); y=row['generated_train_image'].replace('\\','/')
                    if y in rel_to_split and x in mapped:
                        if y in mapped and mapped[y]!=mapped[x]:conflicts.add(y)
                        mapped[y]=mapped[x]
            for k,g in mapped.items():groups[g].add(rel_to_split[k])
        shared={g:sorted(v) for g,v in groups.items() if len(v)>1}
        out['provenance']={'mapped_files':len(mapped),'total_files':len(entries),'conflicting_paths':len(conflicts),'shared_groups':len(shared),'coverage_complete':len(mapped)==len(entries) and not conflicts,'status':'INCOMPLETE' if len(mapped)!=len(entries) or conflicts else ('REVIEW_SHARED_GROUPS' if shared else 'NO_SHARED_RECORDED_GROUPS'),'limitation':'Recorded group IDs are not verified physical palm identities.'}
        (O/f'{tag}_provenance_cross_split.json').write_text(json.dumps(shared,indent=2));write_csv(O/f'{tag}_provenance_unmapped.csv',['path'],[{'path':k} for k in sorted(rel_to_split.keys()-mapped.keys())])
        # Compare byte multisets by class and split, independent of file names.
        comp=[]
        if all((V2/s/c).is_dir() for s in ('val','test') for c in classes):
            for s in ('val','test'):
                for c in classes:
                    aa=Counter(sha(p) for p in files(V2/s/c));bb=Counter(x['sha256'] for x in by[s] if x['class']==c and x['sha256']);comp.append({'split':s,'class':c,'v2':sum(aa.values()),'v3':sum(bb.values()),'matched':sum((aa&bb).values()),'v2_unmatched':sum((aa-bb).values()),'v3_unmatched':sum((bb-aa).values()),'identical':aa==bb})
            write_csv(O/'v2_v3_eval_sha256_comparison.csv',list(comp[0]),comp)
            out['v2_v3_evaluation_content_identical']=all(x['identical'] for x in comp)
    (O/f'{tag}_duplicate_audit.json').write_text(json.dumps(out,indent=2));notes.append({'dataset_audit_completed':tag});return out

def leakage_chart():
    path=O/'classification_v3_duplicate_audit.json'
    if not any(x.get('dataset_audit_completed')=='classification_v3' for x in notes):raise FileNotFoundError('Current run must complete V3 duplicate audit for Figure 32')
    v=js(path);fig,ax=plt.subplots(figsize=(10,6));ax.axis('off');ax.set(xlim=(0,1),ylim=(0,1))
    ax.text(.5,.95,'Classification V3: cross-split screening',ha='center',fontsize=16,weight='bold')
    for x,s in zip((.18,.5,.82),splits):
        z=v['splits'][s];ax.text(x,.79,f'{s.upper()}\n{z["files"]:,} files\n{z["unique_sha256"]:,} unique SHA-256',ha='center',va='center',bbox=dict(boxstyle='round,pad=.6',fc='#e8eef8',ec='#64748b'))
    for i,z in enumerate(v['cross_split']):
        val=z['phash_candidate_pairs'];ax.text(.07,.58-i*.095,f'{z["pair"]}: shared SHA-256 = {z["shared_sha256"]} | pHash candidate pairs = {"not run" if val is None else val}',fontsize=11)
    pr=v['provenance'];ax.text(.07,.26,f'Recorded provenance: {pr["mapped_files"]:,}/{pr["total_files"]:,} mapped | {pr["shared_groups"]} shared recorded groups\nCoverage complete: {pr["coverage_complete"]} | Hash read errors: {v["errors"]}',fontsize=10)
    ax.text(.07,.11,'pHash candidates require human review. No exact matches does not establish zero leakage.\nGroup IDs are not proof of tree-level independence.',fontsize=10,color='#4b5563');save(fig,'32_leakage_screening',path)

for label,fn in [('raw charts',raw_charts),('historical detection charts',historical),('classification charts',classification),('27 sources',source_chart),('28 pipeline',pipeline),('29 evolution',evolution),('30 B7 classes',b7_classes),('31 B11 classes',b11_classes)]:attempt(label,fn)
if not a.logs_only:
    for label,fn in [('V4 live geometry',actual),('21 class samples',class_gallery),('22 class aug',cls_aug),('23 detection aug',det_aug),('24 duplicate examples',duplicate_gallery),('25 B4 corrections',correction_gallery),('26 ROI',roi_gallery),('live classification counts and hashes',compare_live),('V3 duplicate audit',lambda:dataset_audit(V3,'classification_v3')),('V4 duplicate audit',lambda:dataset_audit(V4,'detection_v4',False)),('32 leakage screening',leakage_chart)]:attempt(label,fn)
else:notes.append({'skipped':'32_leakage_screening','reason':'Requires live dataset hash audit'})
(O/'eda_manifest.json').write_text(json.dumps(notes,indent=2,ensure_ascii=False));print(f'Wrote {sum("figure" in x for x in notes)} figures to {O}');print('Check eda_manifest.json for sources and skipped items.')
