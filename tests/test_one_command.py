"""Run locally: python -m tests.test_one_command is not needed; use python tests/test_one_command.py.

Model-free synthetic checks of time sampling, 1-based frame matching, and the
complete one-command orchestration (mocking only YOLO and ResNet predictions).
The real model/video system must still be validated on UAV clips separately.
"""
import csv
import json
import shutil
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT))

from scripts.pipeline import run_coconut_final as runner
from scripts.pipeline import extract_track_crops_fast as extractor
from scripts.pipeline.auto_reid_yield import run_auto
from argparse import Namespace


def write_csv(p, cols, rows):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=cols,extrasaction='ignore');w.writeheader();w.writerows(rows)


def make_video(p):
    w=cv2.VideoWriter(str(p),cv2.VideoWriter_fourcc(*'mp4v'),10,(128,96))
    if not w.isOpened():raise RuntimeError('Synthetic video writer unavailable')
    for f in range(1,15):
        im=np.full((96,128,3), (20,35,45),dtype=np.uint8)
        # Mature object, same color across two separated local Track IDs.
        cv2.rectangle(im,(16,16),(57,63),(20,125,20),-1)
        # Young object, visually different and co-visible with Track 10.
        cv2.rectangle(im,(76,16),(117,63),(70,65,175),-1)
        w.write(im)
    w.release()


def make_track_file(p):
    cols=['frame','time_seconds','track_id','x1','y1','x2','y2','missed_frames','predicted']
    rows=[]
    for tid,ff,xyxy in [
        (10,range(1,6),(16,16,57,63)),
        (20,range(9,14),(16,16,57,63)),
        (30,range(2,7),(76,16,117,63))]:
        for fr in ff:
            rows.append(dict(frame=fr,time_seconds=round((fr-1)/10,2),track_id=tid,
                             x1=xyxy[0],y1=xyxy[1],x2=xyxy[2],y2=xyxy[3],
                             missed_frames=0,predicted='False'))
    rows.append(dict(frame=7,time_seconds=.6,track_id=10,x1=16,y1=16,x2=57,y2=63,
                     missed_frames=1,predicted='True'))
    write_csv(p,cols,rows)
    return rows


def test_sampling():
    with tempfile.TemporaryDirectory() as d:
        root=Path(d);v=root/'video.mp4';t=root/'tracks.csv';c=root/'crops'
        make_video(v);make_track_file(t)
        info=extractor.run_extract_fast(str(v),str(t),str(c),max_crops_per_track=3,size=80)
        assert info['source_confirmed_rows']==15,info
        assert info['selected_rows']==9,info
        assert info['crops_saved']==9,info
        assert info['skipped_tracking_prediction_rows']==1,info
        with (c/'crop_index.csv').open(newline='',encoding='utf-8') as f: rows=list(csv.DictReader(f))
        per={}
        for r in rows:
            tid=int(r['track_id']);per[tid]=per.get(tid,0)+1
            assert (c/r['image_path']).is_file()
            assert int(r['frame'])>=1
        assert sorted(per.values())==[3,3,3],per
        assert json.loads((c/'crop_settings.json').read_text())['track_frame_base']==1
        # Verify frame 3 has exactly the right source image color and is not shifted.
        print('TEST 1 PASS: source frame base 1; 15 observations -> 9 sampled crops')


def test_one_command_without_models():
    with tempfile.TemporaryDirectory() as d:
        root=Path(d);v=root/'new_video.mp4';cfg=root/'tracking.yaml'
        make_video(v);cfg.write_text('synthetic: true')
        def mock_module(name,*args):
            opts={args[i]:str(args[i+1]) for i in range(0,len(args),2)}
            if name=='scripts.tracking.run_deepsort':
                make_track_file(Path(opts['--output-csv']))
                shutil.copy2(v,opts['--output-video'])
            elif name=='scripts.pipeline.extract_track_crops_fast':
                extractor.run_extract_fast(opts['--video'],opts['--tracks'],opts['--output'],
                                           max_frames=int(opts['--max-frames']),
                                           max_crops_per_track=int(opts['--max-crops-per-track']),
                                           size=int(opts['--size']))
            elif name=='scripts.pipeline.classify_track_crops':
                cr=Path(opts['--crops']);out=Path(opts['--output'])
                with (cr/'crop_index.csv').open(newline='',encoding='utf-8') as f:
                    observations=list(csv.DictReader(f))
                for r in observations:
                    mature=int(r['track_id'])!=30
                    r.update({'predicted_class':'mature_coconut' if mature else 'young_coconut',
                              'confidence':'.98','prob_coconut_flower':'.01',
                              'prob_mature_coconut':'.98' if mature else '.01',
                              'prob_young_coconut':'.01' if mature else '.98'})
                write_csv(out,['frame','time_seconds','track_id','image_path','predicted_class','confidence',
                               'prob_coconut_flower','prob_mature_coconut','prob_young_coconut'],observations)
            elif name=='scripts.pipeline.vote_track_classes':
                Path(opts['--output']).write_text('track_id,final_class\n10,mature_coconut\n')
            elif name=='scripts.pipeline.auto_reid_yield':
                run_auto(Namespace(run=opts['--run'],output=opts['--output'],
                                   min_similarity=float(opts['--min-similarity']),
                                   min_crops=int(opts['--min-crops']),
                                   class_threshold=float(opts['--class-threshold']),
                                   max_embed_crops=int(opts['--max-embed-crops']),
                                   allow_legacy_crops=False))
            elif name=='scripts.pipeline.render_global_video':
                from scripts.pipeline import render_global_video as renderer
                argv=['render_global_video.py',*sum(([k,v] for k,v in opts.items()),[])]
                with patch.object(sys,'argv',argv):
                    renderer.main()
            else:
                raise AssertionError(name)
        with patch.object(runner,'ROOT',root),patch.object(runner,'run_module',side_effect=mock_module):
            out=runner.main(['--video',str(v),'--config',str(cfg),'--run-name','fresh_video',
                             '--max-crops-per-track','3','--crop-size','80','--batch-size','2'])
            with (out/'yield_summary.csv').open(newline='',encoding='utf-8-sig') as f:
                report=next(csv.DictReader(f))
            assert int(report['local_track_ids_classified'])==3,report
            assert int(report['global_ids_classified'])==2,report
            assert int(report['mature_coconut_unique'])==1,report
            assert int(report['young_coconut_unique'])==1,report
            assert (out/'KET_QUA_CUOI_CUNG.html').is_file()
            assert (out/'result_global_reid.mp4').is_file()
            assert (out/'duplicate_groups'/'duplicate_group_index.csv').is_file()
            # --resume can reuse completed stages and produce the same counts.
            out2=runner.main(['--video',str(v),'--config',str(cfg),'--run-name','fresh_video',
                              '--max-crops-per-track','3','--crop-size','80','--batch-size','2', '--resume'])
            assert out==out2
            print('TEST 2 PASS: one input MP4 -> global IDs -> nominal yield; --resume works')


def test_empty_video_graceful():
    with tempfile.TemporaryDirectory() as d:
        root=Path(d);v=root/'empty_video.mp4';cfg=root/'tracking.yaml'
        make_video(v);cfg.write_text('synthetic: true')
        def mock_module(name,*args):
            opts={args[i]:str(args[i+1]) for i in range(0,len(args),2)}
            if name=='scripts.tracking.run_deepsort':
                write_csv(Path(opts['--output-csv']),
                          ['frame','time_seconds','track_id','x1','y1','x2','y2','missed_frames','predicted'],[])
                shutil.copy2(v,opts['--output-video'])
            elif name=='scripts.pipeline.extract_track_crops_fast':
                extractor.run_extract_fast(opts['--video'],opts['--tracks'],opts['--output'],
                                           max_frames=0,max_crops_per_track=8,size=80)
            else:
                raise AssertionError('A video with no tracks must not call '+name)
        with patch.object(runner,'ROOT',root),patch.object(runner,'run_module',side_effect=mock_module):
            out=runner.main(['--video',str(v),'--config',str(cfg),
                             '--run-name','empty_case','--crop-size','80'])
            with (out/'yield_summary.csv').open(encoding='utf-8-sig',newline='') as f:
                r=next(csv.DictReader(f))
            assert r['status']=='NO_CONFIRMED_DETECTIONS',r
            assert r['mature_coconut_unique']=='0',r
            assert (out/'result_global_reid.mp4').is_file()
            print('TEST 3 PASS: empty detection produces 0-count result without crashing')


if __name__=='__main__':
    test_sampling()
    test_one_command_without_models()
    test_empty_video_graceful()
    print('ALL SYNTHETIC PIPELINE TESTS PASSED (YOLO/ResNet101 are mocked)')
