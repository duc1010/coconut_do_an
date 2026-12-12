import unittest
import cv2
import numpy as np
from scripts.pipeline.foreground_filter import box_evidence,reject_detection,summarize_tracks,young_color_conflict,can_recover

def image(h,s,v):
    hsv=np.zeros((100,100,3),np.uint8);hsv[:]=(h,s,v)
    return cv2.cvtColor(hsv,cv2.COLOR_HSV2BGR)

class ForegroundTests(unittest.TestCase):
    def test_brown_green_geometry(self):
        b=box_evidence(image(15,180,140),(20,20,60,60))
        g=box_evidence(image(55,180,150),(20,20,60,60))
        self.assertEqual(reject_detection(b),"")
        self.assertEqual(reject_detection(b,legacy_brown_filter=True),"BROWN_DOMINANT")
        self.assertEqual(reject_detection(g),"")
        self.assertEqual(reject_detection(box_evidence(image(55,180,150),(1,1,95,95))),"OVERSIZED_BOX")
        self.assertEqual(reject_detection(box_evidence(image(55,180,150),(1,1,90,10))),"EXTREME_ASPECT")
    def test_ground_requires_context(self):
        img=image(15,140,110)
        img[80:95,40:60]=image(0,0,140)[:15,:20]
        e=box_evidence(img,(40,80,60,95))
        self.assertTrue(e["ground_like"])
        self.assertFalse(box_evidence(image(55,180,150),(40,80,60,95))["ground_like"])
        self.assertFalse(box_evidence(img,(20,10,40,25))["ground_like"])
    def test_multiframe(self):
        rows=[dict(track_id=1,frame=i) for i in range(1,5)]
        e=dict(brown=.5,green=.1,ground_like=False)
        out=summarize_tracks(rows,{(i,1):e for i in range(1,5)})
        self.assertEqual(out[1]["decision"],"KEEP")
        legacy=summarize_tracks(rows,{(i,1):e for i in range(1,5)},legacy_brown_filter=True)
        self.assertEqual(legacy[1]["decision"],"REJECT_BROWN_TRACK")
        e=dict(brown=.3,green=.1,ground_like=False)
        out=summarize_tracks(rows,{(i,1):e for i in range(1,5)})
        self.assertEqual(out[1]["decision"],"KEEP")
        self.assertTrue(young_color_conflict([1],out))
        e=dict(brown=.05,green=.1,ground_like=True)
        out=summarize_tracks(rows,{(i,1):e for i in range(1,5)})
        self.assertEqual(out[1]["decision"],"REJECT_GROUND_LIKE_TRACK")
    def test_low_conf_recovery(self):
        m={i:dict(segment=0,matrix=[[1,0,0],[0,1,0],[0,0,1]]) for i in range(1,8)}
        a={1:(1,[10,10,30,30],3)}
        self.assertTrue(can_recover([11,10,31,30],2,a,m))
        self.assertFalse(can_recover([60,60,80,80],2,a,m))
        self.assertFalse(can_recover([11,10,31,30],5,a,m))
        self.assertFalse(can_recover([11,10,31,30],2,{1:(1,[10,10,30,30],1)},m))
        self.assertFalse(can_recover([11,10,31,30],2,{**a,2:(1,[10,10,30,30],3)},m))

    def test_pipeline_filters_and_backfills_tentative(self):
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace
        from unittest.mock import Mock
        from scripts.pipeline import run_v3_offline as v3
        from web_backend.target_scope import full_frame_scope
        class Scalar:
            def __init__(self,v):self.v=v
            def item(self):return self.v
        class Coords:
            def __init__(self,v):self.v=v
            def cpu(self):return self
            def numpy(self):return np.array(self.v)
        def candidate(rect,confidence):
            return SimpleNamespace(cls=Scalar(0),conf=Scalar(confidence),xyxy=[Coords(rect)])
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            img=image(55,180,150)
            img[:,60:]=image(15,180,140)[:,60:]
            frames=[]
            for i in range(1,5):
                v3.imwrite(root/f"{i}.jpg",img)
                frames.append(dict(frame=i,time_seconds=i/30,image_path=f"{i}.jpg",accepted=True))
            detector=Mock()
            detector.predict.side_effect=lambda **kw:[SimpleNamespace(boxes=[candidate([10,10,35,35],.8),candidate([65,10,90,35],.9)]) for _ in kw["source"]]
            tracker=Mock()
            tracker.update.side_effect=[[dict(track_id=tid,bbox=box,predicted=False,missed_frames=0,confirmed=i>=3) for tid,box in [(1,[10,10,35,35]),(2,[65,10,90,35])]] for i in range(1,5)]
            args=SimpleNamespace(stable_v4=True,strict_v4_filter=True,scope=full_frame_scope(),scope_mode="automatic_full_frame",detect_batch=2)
            observed=v3.track_frames(root,frames,dict(width=100,height=100),detector,tracker,dict(imgsz=768,conf=.35,iou=.4,class_id=0),args,"cpu")
            self.assertEqual(sorted((int(r["frame"]),int(r["track_id"])) for r in observed),[(i,t) for i in range(1,5) for t in (1,2)])
            self.assertEqual(len(v3.read_csv(root/"tracking"/"accepted_detections.csv")),8)
            self.assertEqual(len(v3.read_csv(root/"tracking"/"detections.csv")),8)
            reasons=[r["decision"] for r in v3.read_csv(root/"tracking"/"foreground_detection_audit.csv")]
            self.assertEqual(reasons.count("BROWN_DOMINANT"),0)
            self.assertEqual(reasons.count("ACCEPTED"),8)
            self.assertTrue(all(len(call.args[0])==2 for call in tracker.update.call_args_list))

    def test_closeup_filter_scale_blur(self):
        from scripts.pipeline.foreground_filter import foreground_anchor,reject_distant
        base=dict(green=.6,brown=.02,aspect=1.2,area_fraction=.06,artificial_color=0.)
        anchor=dict(base,detector_short_edge=150,sharpness=70)
        far=dict(base,detector_short_edge=30,sharpness=70)
        tiny=dict(base,detector_short_edge=19,sharpness=80)
        blurry=dict(base,detector_short_edge=40,sharpness=10)
        near=dict(base,detector_short_edge=65,sharpness=50)
        self.assertEqual(foreground_anchor([(anchor,.9)],.35),150)
        self.assertEqual(foreground_anchor([(anchor,.4)],.35),0)
        self.assertEqual(reject_distant(tiny,150),"TOO_SMALL_AT_DETECTOR")
        self.assertEqual(reject_distant(far,150),"SMALL_RELATIVE_TO_FOREGROUND")
        self.assertEqual(reject_distant(blurry,0),"SMALL_BLURRY_OBJECT")
        self.assertEqual(reject_distant(near,150),"")
        self.assertEqual(reject_distant(far,0),"")
    def test_closeup_pipeline_rejects_before_tracking(self):
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace
        from unittest.mock import Mock
        from scripts.pipeline import run_v3_offline as v3
        from web_backend.target_scope import full_frame_scope
        class Scalar:
            def __init__(self,v):self.v=v
            def item(self):return self.v
        class Coords:
            def __init__(self,v):self.v=v
            def cpu(self):return self
            def numpy(self):return np.array(self.v)
        def candidate(rect,confidence):
            return SimpleNamespace(cls=Scalar(0),conf=Scalar(confidence),xyxy=[Coords(rect)])
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            img=np.full((768,432,3),(35,150,55),np.uint8)
            frames=[]
            for i in range(1,5):
                v3.imwrite(root/f"{i}.jpg",img)
                frames.append(dict(frame=i,time_seconds=i/30,image_path=f"{i}.jpg",accepted=True))
            detector=Mock()
            detector.predict.side_effect=lambda **kw:[SimpleNamespace(boxes=[candidate([20,50,170,200],.9),candidate([300,300,330,330],.8)]) for _ in kw["source"]]
            tracker=Mock()
            tracker.update.side_effect=[[dict(track_id=1,bbox=[20,50,170,200],predicted=False,missed_frames=0,confirmed=i>=3)] for i in range(1,5)]
            args=SimpleNamespace(stable_v4=True,strict_v4_filter=True,scene_reid=True,closeup_filter=True,scope=full_frame_scope(),scope_mode="automatic_full_frame",detect_batch=2)
            observed=v3.track_frames(root,frames,dict(width=432,height=768),detector,tracker,dict(imgsz=768,conf=.35,iou=.4,class_id=0),args,"cpu")
            self.assertEqual([r["frame"] for r in observed],[1,2,3,4])
            self.assertEqual(len(v3.read_csv(root/"tracking"/"accepted_detections.csv")),4)
            reasons=[r["decision"] for r in v3.read_csv(root/"tracking"/"foreground_detection_audit.csv")]
            self.assertEqual(reasons.count("SMALL_RELATIVE_TO_FOREGROUND"),4)
            self.assertTrue(all(len(call.args[0])==1 for call in tracker.update.call_args_list))
