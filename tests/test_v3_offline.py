import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
from scripts.pipeline import run_v3_offline as v3


def args(**kw):
    values=dict(max_frames=0,stride=1,min_blur=20.,min_mean=30.,max_mean=225.,
                max_clipped=.65,no_quality_filter=False,jpeg_quality=95,
                detect_batch=2,max_crops_per_track=2,crop_size=64,video="test.mp4",
                min_similarity=.90)
    return SimpleNamespace(**(values|kw))


def row(fr,tid,x=10):
    return dict(frame=fr,time_seconds=(fr-1)/10,track_id=tid,x1=x,y1=10,x2=x+20,y2=30,
                missed_frames=0,predicted=False)


class TestOffline(unittest.TestCase):
    def test_quality_filter(self):
        blank=np.zeros((64,64,3),np.uint8)
        self.assertIn("BLUR",v3.quality_reason(v3.quality_metrics(blank),args()))
        self.assertEqual(v3.quality_reason(v3.quality_metrics(blank),args(no_quality_filter=True)),"")

    def test_smoothing_is_render_only(self):
        raw=[row(1,1),row(3,1,12),row(2,2,40)]
        before=[dict(r) for r in raw]
        result=v3.smooth_tracks(raw)
        self.assertEqual(raw,before)
        interp=[r for r in result if r["overlay_type"]=="INTERPOLATED"]
        self.assertEqual([(r["frame"],r["track_id"]) for r in interp],[(2,1)])
        self.assertTrue(interp[0]["predicted"])
        self.assertEqual(len(v3.smooth_tracks([row(1,1),row(8,1)])),2)
        self.assertEqual(len(v3.smooth_tracks([row(1,1),row(3,1,100)])),2)

    def test_filter_does_not_compress_time(self):
        with tempfile.TemporaryDirectory() as d:
            run=Path(d)
            frames=[]
            img=np.full((64,64,3),128,np.uint8)
            for fr in range(1,4):
                name=f"{fr}.jpg"
                v3.imwrite(run/name,img)
                frames.append(dict(frame=fr,time_seconds=(fr-1)/10,image_path=name,accepted=fr!=2))
            detector=Mock()
            detector.predict.side_effect=[[SimpleNamespace(boxes=[])],[SimpleNamespace(boxes=[])]]
            tracker=Mock()
            tracker.update.return_value=[dict(track_id=1,bbox=[10,10,30,30],missed_frames=0,predicted=False)]
            cfg=dict(imgsz=768,conf=.25,iou=.5,class_id=0)
            result=v3.track_frames(run,frames,dict(width=64,height=64),detector,tracker,cfg,args(),"cpu")
            self.assertEqual(tracker.update.call_count,3)
            self.assertEqual([r["frame"] for r in result],[1,3])
            self.assertEqual(detector.predict.call_count,2)
            self.assertEqual(len(list((run/"tracking"/"detection_frames").glob("*.jpg"))),3)
            self.assertFalse(detector.predict.call_args.kwargs["rect"])

    def test_frames_crops_and_render(self):
        with tempfile.TemporaryDirectory() as d:
            run=Path(d)
            video=run/"test.mp4"
            writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*"mp4v"),10,(64,64))
            self.assertTrue(writer.isOpened())
            rng=np.random.default_rng(42)
            for _ in range(4):
                writer.write(rng.integers(0,256,(64,64,3),dtype=np.uint8))
            writer.release()
            frames,meta=v3.extract_frames(video,run,args(no_quality_filter=True))
            self.assertEqual([r["frame"] for r in frames],[1,2,3,4])
            self.assertEqual(meta["accepted_frames"],4)
            obs=[row(fr,1) for fr in range(1,5)]
            index=v3.select_crops(run,frames,obs,args())
            self.assertEqual(len(index),2)
            self.assertTrue(all((run/"crops"/r["image_path"]).is_file() for r in index))
            out=run/"final_results"
            v3.empty_result(out,run,frames,obs,args())
            v3.render(run,frames,meta,[],out)
            self.assertEqual(v3.read_csv(out/"yield_summary.csv")[0]["status"],"NO_CLASSIFIED_OBSERVATIONS")
            self.assertEqual(v3.read_csv(out/"global_inventory.csv"),[])
            self.assertEqual(len(list((out/"annotated_frames").glob("*.jpg"))),4)
            self.assertEqual(len(v3.read_csv(out/"frame_results.csv")),4)

    def test_v2_reid_interface_and_temporal_guard(self):
        from scripts.pipeline.auto_reid_yield import run_auto
        with tempfile.TemporaryDirectory() as d:
            run=Path(d)
            (run/"tracking").mkdir()
            rng=np.random.default_rng(100)
            img=rng.integers(0,256,(64,64,3),dtype=np.uint8)
            frames=[]
            for fr in range(1,8):
                name=f"{fr}.jpg"
                v3.imwrite(run/name,img)
                frames.append(dict(frame=fr,time_seconds=(fr-1)/10,image_path=name,accepted=True))
            obs=[row(fr,1) for fr in (1,2,3)]+[row(fr,2) for fr in (5,6,7)]+[row(fr,3) for fr in (1,2,3)]
            v3.write_csv(run/"tracking"/"tracks.csv",v3.TRACK,obs)
            index=v3.select_crops(run,frames,obs,args(max_crops_per_track=3))
            self.assertEqual(len(index),9)
            preds=[dict(r,predicted_class="mature_coconut",confidence=.98,
                         prob_coconut_flower=.01,prob_mature_coconut=.98,prob_young_coconut=.01)
                   for r in index]
            v3.write_csv(run/"classification_predictions.csv",v3.PRED,preds)
            v3.module("scripts.pipeline.vote_track_classes","--input",run/"classification_predictions.csv",
                      "--output",run/"track_classification.csv")
            out=run/"final_results"
            run_auto(SimpleNamespace(run=str(run),output=str(out),min_similarity=.90,min_crops=3,
                                     class_threshold=.60,max_embed_crops=3,allow_legacy_crops=False))
            mapping={int(r["local_track_id"]):r["global_id"] for r in v3.read_csv(out/"global_id_mapping.csv")}
            self.assertEqual(len(set(mapping.values())),2)
            self.assertNotEqual(mapping[1],mapping[3])
            summary=v3.read_csv(out/"yield_summary.csv")[0]
            self.assertEqual(int(summary["auto_merges_executed"]),1)
            self.assertEqual(int(summary["mature_coconut_unique"]),2)

    def test_main_initialization_and_empty_video_pipeline(self):
        # Exercise the actual entry point, not just isolated helpers.
        # The synthetic MP4 and empty detector require no GPU or trained weights.
        import sys
        import json
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            video=root/"test.mp4"
            writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*"mp4v"),10,(64,64))
            self.assertTrue(writer.isOpened())
            for _ in range(4):
                writer.write(np.full((64,64,3),128,np.uint8))
            writer.release()
            for name in ("det.pt","cls.pth","config.yaml"):
                (root/name).touch()
            cfg=dict(detector=dict(weights="det.pt",imgsz=768,conf=.25,iou=.5,class_id=0),
                     deepsort={})
            detector=Mock(names={0:"coconut_object"})
            detector.predict.side_effect=lambda **kw: [SimpleNamespace(boxes=[]) for _ in kw["source"]]
            tracker=Mock()
            tracker.update.return_value=[]
            fake_modules={
                "torch":SimpleNamespace(cuda=SimpleNamespace(is_available=lambda:False)),
                "yaml":SimpleNamespace(safe_load=lambda _:cfg),
                "ultralytics":SimpleNamespace(YOLO=lambda _:detector),
                "src.coconut_tracking.deepsort_tracker":SimpleNamespace(CoconutTracker=lambda **kw:tracker),
            }
            with patch.object(v3,"ROOT",root),patch.dict(sys.modules,fake_modules):
                out=v3.main(["--video",str(video),"--run-name","startup","--config","config.yaml",
                    "--cls-weights","cls.pth","--device","auto","--no-quality-filter"])
            settings=json.loads((out.parent/"pipeline_settings.json").read_text(encoding="utf-8"))
            self.assertEqual(settings["device"],"auto")
            self.assertEqual(settings["detector_config"]["imgsz"],768)
            self.assertEqual(settings["cls_size"],224)
            self.assertEqual(detector.predict.call_args.kwargs["imgsz"],768)
            self.assertEqual(settings["resolved_device"],"cpu")
            self.assertEqual(json.loads((out.parent/"run_status.json").read_text())["status"],"COMPLETED")
            self.assertTrue((out/"result_global_reid.mp4").is_file())

    def test_per_frame_annotation_and_interpolation_not_counted(self):
        with tempfile.TemporaryDirectory() as d:
            run=Path(d)
            frames=[]
            for fr in range(1,4):
                name=f"{fr}.jpg"
                v3.imwrite(run/name,np.full((64,64,3),30,np.uint8))
                frames.append(dict(frame=fr,time_seconds=(fr-1)/10,image_path=name,accepted=fr!=2))
            out=run/"final_results"
            out.mkdir()
            v3.write_csv(out/"global_id_mapping.csv",v3.MAP,[dict(local_track_id=1,global_id="G1",merged_track_count=1)])
            v3.write_csv(out/"global_inventory.csv",v3.INV,[dict(global_id="G1",final_class="mature_coconut",status="CONFIRMED",class_confidence=.95)])
            overlay=v3.smooth_tracks([row(1,1),row(3,1)])
            v3.render(run,frames,dict(width=64,height=64,fps=10),overlay,out)
            data=v3.read_csv(out/"frame_results.csv")
            self.assertEqual([int(r["mature_observed"]) for r in data],[1,0,1])
            self.assertEqual([int(r["interpolated_boxes"]) for r in data],[0,1,0])
            self.assertEqual(len(v3.read_csv(out/"frame_objects.csv")),3)
            img=v3.imread(out/"annotated_frames"/"frame_00000001.jpg")
            self.assertGreater(int(img[10,20,1]),100)

    def test_bunch_context_guards_and_no_identity_merge(self):
        from scripts.pipeline.bunch_context import neighbor_pairs,refine
        def inv(g,probs,status,label):
            return dict(global_id=g,num_crops=4,status=status,final_class=label,
                **dict(zip(("prob_coconut_flower","prob_mature_coconut","prob_young_coconut"),probs)))
        target=inv("G1",(.03,.48,.49),"LOW_CLASS_CONFIDENCE","uncertain")
        a=inv("G2",(.01,.96,.03),"CONFIRMED","mature_coconut")
        b=inv("G3",(.01,.95,.04),"CONFIRMED","mature_coconut")
        y=inv("G4",(.01,.04,.95),"CONFIRMED","young_coconut")
        obs=[row(fr,tid,x) for fr in range(1,7) for tid,x in [(1,20),(2,0),(3,40)]]
        # Two mutually close anchors at distance 2 would fail; use 16 px
        # offsets with limited overlap (4/36 < .25), giving mutual distance 1.6.
        obs=[row(fr,tid,x) for fr in range(1,7) for tid,x in [(1,20),(2,4),(3,36)]]
        mapping={1:"G1",2:"G2",3:"G3",4:"G4"}
        pairs=neighbor_pairs(obs,mapping)
        new,audit=refine([target,a,b],pairs)
        self.assertEqual(new[0]["final_class"],"mature_coconut")
        self.assertEqual(new[0]["status"],"CONFIRMED_CONTEXT")
        self.assertEqual(len(new),3)
        self.assertEqual(target["final_class"],"uncertain")
        # Nearby opposing mature/young anchors must block propagation.
        mixed=neighbor_pairs(obs+[row(fr,4,52) for fr in range(1,7)],mapping)
        new,audit=refine([target,a,b,y],mixed)
        self.assertEqual(new[0]["final_class"],"uncertain")
        self.assertEqual(audit[0]["reason"],"MIXED_MATURITY_NEIGHBORS")
        flower=inv("G1",(.96,.02,.02),"CONFIRMED","coconut_flower")
        new,_=refine([flower,a,b],pairs)
        self.assertEqual(new[0]["final_class"],"coconut_flower")
        # Too few co-visible frames cannot supply support.
        new,_=refine([target,a,b],neighbor_pairs(obs[:3],mapping))
        self.assertEqual(new[0]["final_class"],"uncertain")

    def test_all_global_id_images_including_singletons(self):
        from scripts.pipeline.export_global_id_images import export_global_images
        with tempfile.TemporaryDirectory() as d:
            run=Path(d)
            out=run/"final_results"
            out.mkdir()
            crops=run/"crops"
            crops.mkdir()
            index=[]
            for tid in (1,2,3):
                file=f"{tid}.jpg"
                v3.imwrite(crops/file,np.full((64,64,3),tid*40,np.uint8))
                index.append(dict(track_id=tid,frame=tid,image_path=file))
            v3.write_csv(crops/"crop_index.csv",v3.INDEX,index)
            v3.write_csv(out/"global_id_mapping.csv",v3.MAP,[dict(local_track_id=t,global_id=g)
                for t,g in [(1,"G00001"),(2,"G00001"),(3,"G00002")]])
            v3.write_csv(out/"global_inventory.csv",v3.INV,[
                dict(global_id="G00001",final_class="mature_coconut",status="CONFIRMED",class_confidence=.95),
                dict(global_id="G00002",final_class="uncertain",status="LOW_CLASS_CONFIDENCE",class_confidence=.51)])
            folder=export_global_images(run)
            self.assertEqual(len(list(folder.glob("G*.jpg"))),2)
            self.assertEqual(len(list((folder/"members").rglob("*.jpg"))),3)
            self.assertTrue((folder/"G00002_uncertain.jpg").is_file())
            self.assertEqual(len(v3.read_csv(folder/"global_id_image_index.csv")),2)
            self.assertTrue((folder/"ALL_GLOBAL_IDS.html").is_file())

    def test_invalid_arguments(self):
        with self.assertRaises(SystemExit):
            v3.arguments(["--video","a.mp4","--run-name","../bad"])
        with self.assertRaises(SystemExit):
            v3.arguments(["--video","a.mp4","--run-name","ok","--stride","0"])


if __name__=="__main__":
    unittest.main()


class FastRuntimeTests(unittest.TestCase):
    def test_bounded_image_writes_flush_and_snapshot(self):
        from scripts.pipeline.fast_runtime import image_writes,flush_images
        with tempfile.TemporaryDirectory() as tmp:
            image=np.full((16,16,3),77,dtype=np.uint8)
            with image_writes(True):
                for i in range(7):
                    v3.imwrite(Path(tmp)/f"{i}.jpg",image)
                image[:]=0
                flush_images()
                self.assertEqual(len(list(Path(tmp).glob("*.jpg"))),7)
            self.assertTrue(np.all(v3.imread(Path(tmp)/"6.jpg")==77))

    def test_batch_backoff_preserves_order(self):
        from scripts.pipeline.fast_runtime import batch_predict
        def predict(batch):
            if len(batch)>2:raise RuntimeError("CUDA out of memory")
            return [x*2 for x in batch]
        self.assertEqual(batch_predict(predict,list(range(7)),lambda:None),list(range(0,14,2)))
        with self.assertRaisesRegex(RuntimeError,"unrelated"):
            batch_predict(lambda _: (_ for _ in ()).throw(RuntimeError("unrelated")),[1,2],lambda:None)

    def test_cached_crop_scores_keep_selection(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp)
            frames=[]
            obs=[]
            for i in range(1,5):
                name=f"frame_{i}.jpg"
                v3.imwrite(run/name,np.full((64,64,3),100+i,dtype=np.uint8))
                frames.append(dict(frame=i,image_path=name))
                obs.append(dict(frame=i,time_seconds=i/30,track_id=1,x1=10,y1=10,x2=40,y2=40,predicted=False,missed_frames=0))
            a=args(fast_runtime=True)
            a._crop_metrics={(r["frame"],1):v3.crop_score(v3.imread(run/frames[r["frame"]-1]["image_path"]),v3.box_of(r)) for r in obs}
            with patch.object(v3,"crop_score",side_effect=AssertionError("cache miss")):
                result=v3.select_crops(run,frames,obs,a)
            self.assertEqual(len(result),2)
