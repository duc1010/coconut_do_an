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
