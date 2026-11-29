"""ONE COMMAND, NEW UAV MP4 -> Detection/DeepSORT -> sampled crops -> ResNet101
-> automatic 0.90 Global Re-ID -> unique stage inventory -> nominal harvest.

Existing model checkpoints and V1 modules are deliberately reused, unchanged.
No old tracks.csv, manual review, or existing 35,111 crop directory is required.
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import math
import re
import shutil
import subprocess
import sys

import cv2
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def abspath(value):
    p=Path(value).expanduser()
    return p.resolve() if p.is_absolute() else (ROOT/p).resolve()


def run_module(mod, *argv):
    cmd=[sys.executable,'-m',mod,*[str(v) for v in argv]]
    print('\nRUN:',subprocess.list2cmdline(cmd),flush=True)
    subprocess.run(cmd,cwd=ROOT,check=True)


def csv_count(path):
    with path.open('r',newline='',encoding='utf-8-sig') as f:
        rd=csv.DictReader(f)
        if rd.fieldnames is None:
            raise ValueError(f'CSV has no header: {path}')
        return sum(1 for _ in rd)


def mark(stage, run):
    (run/f'.stage_{stage}.ok').write_text(datetime.now(timezone.utc).isoformat(),encoding='utf-8')


def done(stage,run,outputs):
    return (run/f'.stage_{stage}.ok').is_file() and all(p.is_file() for p in outputs)


def stage(stage_name,run,outputs,fn,resume):
    if resume and done(stage_name,run,outputs):
        print(f'[RESUME] Skip completed stage: {stage_name}',flush=True)
        return
    if resume and any(p.exists() for p in outputs):
        raise RuntimeError(
            f'Incomplete stage {stage_name}; partial output exists. Nothing was deleted automatically. '
            f'Inspect {outputs}; move/delete ONLY partial files from this failed stage before --resume.')
    fn()
    missing=[str(x) for x in outputs if not x.is_file()]
    if missing:
        raise RuntimeError(f'{stage_name} reported success but outputs missing: {missing}')
    mark(stage_name,run)


def zero_result(run,video,sim):
    """A valid video without tracked fruit must produce 0, not raise No crops."""
    out=run/'final_results'
    out.mkdir(exist_ok=False)
    inv_cols=['global_id','local_track_ids','num_local_tracks','first_frame','last_frame',
              'num_crops','final_class','status','prob_coconut_flower',
              'prob_mature_coconut','prob_young_coconut','class_confidence']
    map_cols=['local_track_id','global_id','merged_track_count']
    for fname,cols in [('global_inventory.csv',inv_cols),('global_id_mapping.csv',map_cols)]:
        with (out/fname).open('x',newline='',encoding='utf-8-sig') as f:
            csv.writer(f).writerow(cols)
    yield_data={
        'video_run':run.name,'status':'NO_CONFIRMED_DETECTIONS','reid_similarity_threshold':sim,
        'local_track_ids_classified':0,'global_ids_classified':0,'auto_merges_executed':0,
        'mature_coconut_unique':0,'young_coconut_unique':0,'coconut_flower_structures_unique':0,
        'uncertain_global_ids':0,'visible_fruit_inventory':0,
        'harvest_1_to_2_months_nominal_fruits':0,
        'harvest_3_to_4_months_nominal_fruits':0,
        'harvest_5_to_6_months_nominal_fruits':'',
        'method_note':'No tracked crops in this video. Detection can miss objects; this is not proof of no fruit.',
    }
    with (out/'yield_summary.csv').open('x',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(yield_data));w.writeheader();w.writerow(yield_data)
    (out/'yield_summary.json').write_text(json.dumps(yield_data,indent=2,ensure_ascii=False),encoding='utf-8')
    shutil.copy2(video,out/'result_global_reid.mp4')
    for sub in ('duplicate_groups','high_similarity_pairs','uncertain_pairs'):
        (out/sub).mkdir()
    return out


def html_report(out,vid,settings):
    with (out/'yield_summary.csv').open('r',newline='',encoding='utf-8-sig') as f:
        row=next(csv.DictReader(f))
    mature=row.get('mature_coconut_unique','0'); young=row.get('young_coconut_unique','0')
    flower=row.get('coconut_flower_structures_unique','0');uncertain=row.get('uncertain_global_ids','0')
    def file_link(filename,label):
        fp=out/filename
        return f'<a href="{html.escape(fp.resolve().as_uri(),quote=True)}">{html.escape(label)}</a>' if fp.exists() else ''
    body=f'''<!doctype html><html lang="vi"><head><meta charset="utf-8"/>
    <title>Coconut Yield – {html.escape(out.parent.name)}</title>
    <style>body{{max-width:900px;margin:30px auto;padding:0 16px;font:16px Arial;color:#213148}}
    h1{{color:#154e68}} .grid{{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}}
    .box{{border:1px solid #ced8df;border-radius:8px;padding:17px}} .num{{font-size:30px;font-weight:bold}}
    .muted{{color:#647587}} a{{color:#0b6c89;display:inline-block;margin:7px}}</style></head><body>
    <h1>KẾT QUẢ ĐẾM DỪA VÀ DỰ KIẾN THU HOẠCH</h1>
    <p class="muted">Nguồn: {html.escape(str(vid))}<br>
    Global Re-ID tự động; similarity ≥ {settings['min_similarity']:.2f}; không có bước review.</p>
    <div class="grid">
    <div class="box">Dừa trưởng thành<div class="num">{html.escape(str(mature))}</div></div>
    <div class="box">Dừa non<div class="num">{html.escape(str(young))}</div></div>
    <div class="box">Hoa / cụm hoa<div class="num">{html.escape(str(flower))}</div></div>
    </div>
    <h2>Dự kiến thu hoạch (quy tắc giả định)</h2>
    <div class="grid"><div class="box">1–2 tháng<div class="num">{html.escape(str(mature))} trái</div></div>
    <div class="box">3–4 tháng<div class="num">{html.escape(str(young))} trái</div></div>
    <div class="box">5–6 tháng<div class="num">Chưa tính</div></div></div>
    <p>Global ID chưa đủ chắc chắn: <strong>{html.escape(str(uncertain))}</strong>.</p>
    <p>{file_link('yield_summary.csv','Báo cáo CSV')} {file_link('yield_summary.json','Báo cáo JSON')}
    {file_link('global_inventory.csv','Danh sách Global ID')}
    {file_link('result_global_reid.mp4','Video kết quả')}</p>
    <p>{file_link('duplicate_groups/duplicate_group_index.csv','Các nhóm tự động gộp')}
    {file_link('high_similarity_pairs/all_pairs_ge_threshold.csv','Các cặp similarity cao')}</p>
    <p class="muted"><b>Giới hạn:</b> Similarity là độ giống đặc trưng màu/cạnh,
    không phải xác suất đúng. Cặp gộp sai hoặc bỏ sót vẫn có thể xảy ra.
    Kết quả là số vật thể quan sát được; không phải dự báo sản lượng sinh học đã được kiểm chứng.
    Hoa dừa chưa được quy đổi thành số trái trong 5–6 tháng.</p></body></html>'''
    (out/'KET_QUA_CUOI_CUNG.html').write_text(body,encoding='utf-8')
    return row


def arguments(argv=None):
    p=argparse.ArgumentParser(description='One-command new UAV MP4 -> automatic coconut Global Re-ID and yield')
    p.add_argument('--video',required=True,help='Path to NEW original unannotated MP4')
    p.add_argument('--run-name',default=None,help='Optional unique folder under outputs/pipeline_final (auto if omitted)')
    p.add_argument('--config',default='configs/tracking/deepsort.yaml',help='Existing YAML with YOLO weights/DeepSORT settings')
    p.add_argument('--max-frames',type=int,default=0,help='0 means entire MP4')
    p.add_argument('--max-crops-per-track',type=int,default=8,help='Sample at most 8 time-spaced observations per ID; 0=all')
    p.add_argument('--crop-size',type=int,default=1080,help='Square crop output resolution')
    p.add_argument('--batch-size',type=int,default=16)
    p.add_argument('--min-similarity',type=float,default=.90)
    p.add_argument('--min-crops',type=int,default=3,help='Minimum classified crops for a confirmed Global ID')
    p.add_argument('--class-threshold',type=float,default=.60)
    p.add_argument('--skip-render',action='store_true',help='Skip final annotated MP4 creation')
    p.add_argument('--resume',action='store_true',help='Resume an existing --run-name after a completed stage')
    a=p.parse_args(argv)
    if a.max_frames<0 or a.max_crops_per_track<0 or a.crop_size<64 or a.batch_size<1 or a.min_crops<1:
        p.error('Invalid numeric option: max-frames/crops >=0, crop-size>=64, batch-size/min-crops>=1')
    if (not math.isfinite(a.min_similarity) or not 0<=a.min_similarity<=1 or
        not math.isfinite(a.class_threshold) or not 0<=a.class_threshold<=1):
        p.error('--min-similarity/--class-threshold must be finite in [0,1]')
    if a.run_name and (a.run_name in ('.','..') or Path(a.run_name).name!=a.run_name
                       or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,79}',a.run_name)):
        p.error('--run-name must be a simple folder name (letters, digits, _, -, .)')
    if a.resume and not a.run_name:
        p.error('--resume requires --run-name of an existing output folder')
    return a


def main(argv=None):
    a=arguments(argv)
    vid,config=abspath(a.video),abspath(a.config)
    if not vid.is_file():
        raise FileNotFoundError(f'Original MP4 not found: {vid}')
    if vid.suffix.lower()!='.mp4':
        raise ValueError(f'Expected original MP4 video: {vid}')
    if not config.is_file():
        raise FileNotFoundError(f'Tracking YAML config missing: {config}')
    cap_check=cv2.VideoCapture(str(vid))
    try:
        opened=cap_check.isOpened()
        readable, first_frame=cap_check.read() if opened else (False,None)
        if not opened or not readable or first_frame is None:
            raise RuntimeError(f'Input MP4 cannot be decoded: {vid}')
    finally:
        cap_check.release()
    run_name=a.run_name
    if run_name is None:
        base=re.sub(r'[^A-Za-z0-9_-]+','_',vid.stem)[:35].strip('_') or 'video'
        run_name=f'{base}_{datetime.now().strftime("%Y%m%d_%H%M%S_%f")}'
    run=ROOT/'outputs'/'pipeline_final'/run_name
    settings={
        'video':str(vid),'video_size_bytes':vid.stat().st_size,
        'video_modified_ns':vid.stat().st_mtime_ns,
        'tracking_config':str(config),'max_frames':a.max_frames,
        'max_crops_per_track':a.max_crops_per_track,'crop_size':a.crop_size,
        'batch_size':a.batch_size,'min_similarity':a.min_similarity,
        'min_crops':a.min_crops,'class_threshold':a.class_threshold,
        'skip_render':a.skip_render,
        'model_policy':'Existing tracking YAML + existing CoconutClassifier checkpoint',
        'run_name':run_name,'manual_review':False,
        'notes':'Baseline heuristic Global Re-ID without physical-object GT validation'
    }
    if run.exists() and not a.resume:
        raise FileExistsError(f'Run already exists: {run}. Choose another --run-name or use --resume.')
    if not run.exists() and a.resume:
        raise FileNotFoundError(f'Cannot resume nonexistent run: {run}')
    if not a.resume:
        run.mkdir(parents=True)
        (run/'pipeline_settings.json').write_text(json.dumps(settings,indent=2,ensure_ascii=False),encoding='utf-8')
    else:
        previous=json.loads((run/'pipeline_settings.json').read_text(encoding='utf-8'))
        if previous!=settings:
            raise RuntimeError('Resume options/video metadata differ from original run; refusing to mix results')
    tr_dir=run/'tracking'; tr=tr_dir/'tracks.csv'; tr_video=tr_dir/'result.mp4'
    crops=run/'crops';pred=run/'classification_predictions.csv';vote=run/'track_classification.csv'
    final=run/'final_results'
    print('\n=== COCONUT ONE-COMMAND FINAL PIPELINE ===',flush=True)
    print('Video:',vid,'\nRun:',run,'\nRe-ID threshold:',a.min_similarity,flush=True)
    print(f'Fast crop cap: {a.max_crops_per_track} per Local Track ID (0 = all)',flush=True)
    print('[1/6] YOLO + DeepSORT',flush=True)
    stage('tracking',run,[tr,tr_video],lambda:run_module(
        'scripts.tracking.run_deepsort','--config',config,'--video',vid,
        '--output-video',tr_video,'--output-csv',tr,'--max-frames',a.max_frames),a.resume)
    print('[2/6] Time-spaced crop sampling',flush=True)
    stage('crops',run,[crops/'crop_index.csv',crops/'crop_settings.json'],lambda:run_module(
        'scripts.pipeline.extract_track_crops_fast','--video',vid,'--tracks',tr,'--output',crops,
        '--max-frames',a.max_frames,'--max-crops-per-track',a.max_crops_per_track,'--size',a.crop_size),a.resume)
    n_crop=csv_count(crops/'crop_index.csv')
    if n_crop==0:
        if not done('finalized',run,[final/'yield_summary.csv']):
            if final.exists():raise FileExistsError('Partial final_result exists: '+str(final))
            zero_result(run,vid,a.min_similarity)
            html_report(final,vid,settings)
            mark('finalized',run)
        print('FINALIZED | No confirmed track crops. All visible counts=0; model may miss fruit.',flush=True)
        print('Open:',final/'KET_QUA_CUOI_CUNG.html',flush=True)
        return final
    print(f'Only {n_crop} representative crops need classification (instead of every tracking observation).',flush=True)
    print('[3/6] ResNet101 classification',flush=True)
    stage('classification',run,[pred],lambda:run_module(
        'scripts.pipeline.classify_track_crops','--crops',crops,'--output',pred,
        '--batch-size',a.batch_size),a.resume)
    print('[4/6] Local track voting',flush=True)
    stage('voting',run,[vote],lambda:run_module(
        'scripts.pipeline.vote_track_classes','--input',pred,'--output',vote),a.resume)
    print('[5/6] Automatic Global Re-ID + unique count + nominal harvest',flush=True)
    stage('global_reid',run,[final/'yield_summary.csv',final/'global_inventory.csv',final/'global_id_mapping.csv'],lambda:run_module(
        'scripts.pipeline.auto_reid_yield','--run',run,'--output',final,
        '--min-similarity',a.min_similarity,'--min-crops',a.min_crops,
        '--class-threshold',a.class_threshold,'--max-embed-crops',max(1,min(8,a.max_crops_per_track or 8))),a.resume)
    print('[6/6] Final video overlay',flush=True)
    if not a.skip_render:
        stage('render',run,[final/'result_global_reid.mp4'],lambda:run_module(
            'scripts.pipeline.render_global_video','--video',vid,'--tracks',tr,
            '--mapping',final/'global_id_mapping.csv','--inventory',final/'global_inventory.csv',
            '--output-video',final/'result_global_reid.mp4','--max-frames',a.max_frames),a.resume)
    summary=html_report(final,vid,settings)
    mark('finalized',run)
    print('\n=== AUTOMATIC RUN COMPLETE ===',flush=True)
    print(f"Mature: {summary.get('mature_coconut_unique',0)} | Young: {summary.get('young_coconut_unique',0)} | "
          f"Flower: {summary.get('coconut_flower_structures_unique',0)} | Uncertain: {summary.get('uncertain_global_ids',0)}",flush=True)
    print('Harvest nominal 1–2 months:',summary.get('harvest_1_to_2_months_nominal_fruits',0),flush=True)
    print('Harvest nominal 3–4 months:',summary.get('harvest_3_to_4_months_nominal_fruits',0),flush=True)
    print('Harvest 5–6 months: NOT ESTIMATED (flowers excluded)',flush=True)
    print('Open:',final/'KET_QUA_CUOI_CUNG.html',flush=True)
    print('Report:',final/'yield_summary.csv',flush=True)
    return final

if __name__=='__main__':
    main()
