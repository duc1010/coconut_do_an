import os
import tempfile
import unittest
import json
from pathlib import Path
from unittest.mock import patch

TMP=tempfile.TemporaryDirectory()
os.environ["COCONUT_WEB_DATA"]=TMP.name
os.environ["DATABASE_URL"]="sqlite:///"+(Path(TMP.name)/"test.db").as_posix()
from fastapi.testclient import TestClient
from web_backend.app import app
from web_backend.db import Base,engine,Session,Job
from web_backend.worker import claim

class WebTests(unittest.TestCase):
    def setUp(self):
        Base.metadata.drop_all(engine)
        self.client=TestClient(app)
        self.client.__enter__()
    def tearDown(self):
        self.client.__exit__(None,None,None)
    def upload(self):
        return self.client.post("/api/jobs",files={"file":("test.mp4",b"\x00\x00\x00\x18ftypisom"+b"\x00"*40,"video/mp4")},data={"bunch_context":"true","confidence":".3"})
    def test_upload_queue_and_claim(self):
        r=self.upload()
        self.assertEqual(r.status_code,202,r.text)
        jid=r.json()["id"]
        self.assertEqual(claim(),jid)
        self.assertIsNone(claim())
        self.assertEqual(self.client.get("/api/jobs/"+jid).json()["status"],"running")
        self.assertEqual(self.client.get("/api/jobs/"+jid+"/results").status_code,409)
    def test_model_profile_snapshot_and_legacy(self):
        from web_backend import model_profile as p
        profile=self.client.get("/api/model-profile").json()
        self.assertEqual(profile["profile"]["detection"]["image_size"],768)
        self.assertEqual(profile["profile"]["classification"]["image_size"],768)
        response=self.upload()
        self.assertEqual(response.status_code,202,response.text)
        j=response.json()
        self.assertEqual(j["model"]["confidence"],.3)
        self.assertTrue(j["model"]["bunch_context"])
        frozen=p.read_snapshot(j["id"])
        self.assertEqual(frozen["profile_sha256"],p.digest(frozen["profile"]))
        args=p.worker_arguments(frozen["profile"],p.job_folder(j["id"]),j["id"],"cpu")
        self.assertEqual(args[args.index("--det-size")+1],"768")
        self.assertEqual(args[args.index("--cls-size")+1],"768")
        self.assertEqual(args[args.index("--cls-model")+1],"mobilenet_v2")
        self.assertEqual(profile["profile"]["detection"]["model"],"yolov8s_refined")
        self.assertEqual(profile["profile"]["classification"]["model"],"mobilenet_v2")
        self.assertIn("--stable-v4",args)
        self.assertIn("--strict-v4-filter",args)
        self.assertNotIn("--legacy-brown-filter",args)
        old_profile={**frozen["profile"],"pipeline":{**frozen["profile"]["pipeline"],"revision":"v4-web-009"}}
        old_args=p.worker_arguments(old_profile,p.job_folder(j["id"]),j["id"],"cpu")
        self.assertIn("--legacy-brown-filter",old_args)
        self.assertIn("--scene-reid",args)
        self.assertIn("--closeup-filter",args)
        self.assertIn("--balanced-v4",args)
        self.assertIn("--fast-runtime",args)
        self.assertIn("--scene-consensus",args)
        self.assertNotIn("--force-bunch-majority",args)
        self.assertIn("--maturity-evidence",args)
        self.assertNotIn("--temporal-maturity",args)
        self.assertIn("--independent-size",args)
        self.assertIn("--exclude-nearby-size-refs",args)
        self.assertIn("--bunch-first-size",args)
        self.assertNotIn("--bunch-first-size",old_args)
        self.assertNotIn("--exclude-nearby-size-refs",old_args)
        self.assertNotIn("--independent-size",old_args)
        self.assertNotIn("--temporal-maturity",old_args)
        self.assertNotIn("--maturity-evidence",old_args)
        self.assertIn("--repair-duplicate-overlap",args)
        self.assertIn("--repair-sparse-overlap",args)
        self.assertIn("--repair-bracketed-overlap",args)
        self.assertEqual(args[args.index("--min-global-frame-ratio")+1],"0.04")
        self.assertNotIn("--min-global-frame-ratio",old_args)
        self.assertNotIn("--repair-bracketed-overlap",old_args)
        self.assertNotIn("--repair-sparse-overlap",old_args)
        self.assertNotIn("--repair-duplicate-overlap",old_args)
        self.assertNotIn("--force-bunch-majority",old_args)
        self.assertNotIn("--scene-consensus",old_args)
        self.assertEqual(args[args.index("--detect-batch")+1],"8")
        self.assertEqual(args[args.index("--cls-batch")+1],"4")
        self.assertNotIn("--fast-runtime",old_args)
        self.assertNotIn("--relaxed-reid",args)
        self.assertEqual(args[args.index("--interpolate-gap")+1],"20")
        self.assertNotIn("--deep-similarity",args)
        self.assertEqual(args[args.index("--min-crops")+1],"1")
        self.assertEqual(args[args.index("--class-threshold")+1],"0.0")
        self.assertNotIn("--relaxed-reid",old_args)
        self.assertEqual(old_args[old_args.index("--deep-similarity")+1],"0.75")
        self.assertEqual(args[args.index("--min-similarity")+1],"0.75")
        self.assertEqual(profile["profile"]["reid"]["similarity_threshold"],.75)
        self.assertEqual(len(frozen["target_scope"]),2)
        self.assertEqual(frozen["target_scope_mode"],"automatic_full_frame")
        self.assertEqual(j["model"]["target_scope_mode"],"automatic_full_frame")
        self.assertEqual(args[args.index("--context-weight")+1],"0.45")
        changed=p.load_profile()
        changed["detection"]["image_size"]=640
        with patch("web_backend.model_profile.load_profile",return_value=changed):
            self.assertEqual(self.client.get("/api/jobs/"+j["id"]).json()["model"]["det_size"],768)
            r=self.client.post("/api/jobs",files={"file":("a.mp4",b"\0"*20,"video/mp4")},data={"profile_sha256":profile["profile_sha256"]})
            self.assertEqual(r.status_code,409)
        with Session.begin() as s:s.add(Job(id="legacy-test",filename="old.mp4",status="completed"))
        self.assertEqual(self.client.get("/api/jobs/legacy-test").json()["model"]["origin"],"legacy_unknown")
    def test_optional_manual_scope_and_invalid_scope(self):
        mp4={"file":("test.mp4",b"\x00\x00\x00\x18ftypisom"+b"\x00"*40,"video/mp4")}
        regions=[dict(t=t,x=.1,y=.1,w=.6,h=.6) for t in (0,1)]
        response=self.client.post("/api/jobs",files=mp4,data={"target_scope":json.dumps(regions)})
        self.assertEqual(response.status_code,202,response.text)
        self.assertEqual(response.json()["model"]["target_scope_mode"],"manual_keyframes")
        response=self.client.post("/api/jobs",files=mp4,data={"target_scope":"[]"})
        self.assertEqual(response.status_code,422)
    def test_forecast_and_storage_delete(self):
        from web_backend.forecast import forecast
        from web_backend.db import DATA
        outlook=forecast(dict(mature_coconut_unique=8,young_coconut_unique=4,coconut_flower_structures_unique=1,uncertain_global_ids=2))
        self.assertEqual([w["estimated_fruits"] for w in outlook["windows"]],[8,4,7])
        self.assertEqual(outlook["estimated_total"],19)
        self.assertEqual(outlook["observed_fruit"],12)
        j=self.upload().json()["id"]
        self.assertEqual(self.client.delete("/api/jobs/"+j+"?confirm=true").status_code,409)
        with Session.begin() as s:s.get(Job,j).status="completed"
        self.assertGreater(self.client.get("/api/storage").json()["total_bytes"],0)
        self.assertEqual(self.client.delete("/api/jobs/"+j).status_code,400)
        self.assertEqual(self.client.delete("/api/jobs/"+j+"?confirm=true").status_code,200)
        self.assertFalse((DATA/"uploads"/j).exists())
        self.assertEqual(self.client.get("/api/jobs/"+j).status_code,404)
    def test_worker_keeps_profile_and_encodes(self):
        from web_backend import worker,model_profile
        from web_backend.db import DATA
        from contextlib import contextmanager
        j=self.upload().json()["id"]
        final=Path(TMP.name)/"worker-fixture"/"final_results"
        final.mkdir(parents=True,exist_ok=True)
        for name in ("yield_summary.json","global_inventory.csv","global_id_images/ALL_GLOBAL_IDS.html","result_global_reid.mp4"):
            p=final/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text("{}")
        class FakeProcess:
            stdout=["=== classification ===\n"]
            def wait(self):return 0
        @contextmanager
        def fake_popen(*a,**kw):yield FakeProcess()
        def fingerprint(p):
            self.assertIsInstance(p,dict)
            return dict(detection={},classification={},pipeline_source_sha256="test")
        with patch("web_backend.worker.run_dir",return_value=final.parent),patch("web_backend.worker.subprocess.Popen",fake_popen),patch("web_backend.worker.profiles.fingerprint",side_effect=fingerprint),patch("web_backend.worker.save_forecast") as forecast_mock,patch("web_backend.worker.encode",return_value=True):
            worker.process(j)
            forecast_mock.assert_called_once_with(final)
        self.assertEqual(self.client.get("/api/jobs/"+j).json()["status"],"completed")
    def test_invalid_upload(self):
        self.assertEqual(self.client.post("/api/jobs",files={"file":("a.jpg",b"abc","image/jpeg")}).status_code,415)
        self.assertEqual(self.client.post("/api/jobs",files={"file":("a.mp4",b"not an mp4 header","video/mp4")}).status_code,422)
    def test_feedback_health_and_metrics(self):
        self.assertEqual(self.client.get("/health").status_code,200)
        self.assertIn("coconut_jobs",self.client.get("/metrics").text)
        self.assertEqual(self.client.post("/api/feedback",json={"rating":5,"comment":"test"}).status_code,200)
        self.assertEqual(self.client.get("/api/feedback").json()[0]["rating"],5)
        self.assertEqual(self.client.post("/api/feedback",json={}).status_code,422)
    def test_annotations_persist_and_artifact_guard(self):
        jid=self.upload().json()["id"]
        with Session.begin() as s:s.get(Job,jid).status="completed"
        root=Path(TMP.name)/jid
        root.mkdir()
        (root/"video_metadata.json").write_text(json.dumps({"decoded_frames":2,"width":100,"height":100}))
        with patch("web_backend.app.run_dir",return_value=root):
            body={"frame":1,"boxes":[{"x":.1,"y":.1,"width":.3,"height":.3,"label":"young_coconut"}]}
            self.assertEqual(self.client.post("/api/jobs/"+jid+"/annotations",json=body).status_code,200)
            self.assertEqual(self.client.get("/api/jobs/"+jid+"/annotations/1").json()["source"],"human")
            self.assertEqual(self.client.post("/api/jobs/"+jid+"/annotations",json={**body,"frame":3}).status_code,404)
            body["boxes"][0]["width"]=1
            self.assertEqual(self.client.post("/api/jobs/"+jid+"/annotations",json=body).status_code,422)
            self.assertEqual(self.client.get("/api/jobs/"+jid+"/files/not-exist.jpg").status_code,404)
            self.assertEqual(self.client.post("/api/jobs/"+jid+"/feedback",json={"vote":"correct"}).status_code,200)
