import unittest
import numpy as np
import cv2
from scripts.pipeline.scene_reid import verify_geometry
from scripts.pipeline.foreground_filter import box_evidence,reject_detection
from scripts.pipeline.auto_reid_yield import automatic_groups

class SceneTests(unittest.TestCase):
    def test_position_and_local_support(self):
        a=[40,40,60,60];b=[50,45,70,65]
        x=np.array([[i,j] for i in range(15,100,10) for j in range(15,100,10)],dtype=np.float32)
        y=x+[10,5]
        m=np.array([[1.,0,10],[0,1.,5],[0,0,1.]])
        self.assertTrue(verify_geometry(a,b,m,x,y))
        self.assertFalse(verify_geometry(a,[75,45,95,65],m,x,y))
        self.assertFalse(verify_geometry(a,b,m,x[:10],y[:10]))
    def test_magenta_logo(self):
        im=np.full((100,100,3),(140,30,210),np.uint8)
        cv2.circle(im,(50,50),20,(245,245,245),8)
        e=box_evidence(im,[10,10,90,90])
        self.assertEqual(reject_detection(e,graphics=True),"GRAPHIC_COLOR_DOMINANT")
        im[:]=(35,150,55)
        self.assertEqual(reject_detection(box_evidence(im,[10,10,90,90]),graphics=True),"")
    def test_co_visibility_still_blocks(self):
        f={1:np.array([1.,0.]),2:np.array([1.,0.])}
        means={i:np.array([.01,.98,.01]) for i in f}
        d,p,*_=automatic_groups(f,{1:{1,2},2:{2,3}},means,.8,lambda i,j:True,f)
        self.assertEqual(len(d.member),2)
        self.assertEqual(p[0]["decision"],"BLOCKED_TEMPORAL_OVERLAP")
        d,p,*_=automatic_groups(f,{1:{1,2},2:{200,201}},means,.8,lambda i,j:True,f)
        self.assertEqual(len(d.member),1)

    def test_deep_threshold_override(self):
        f={1:np.array([1.,0.]),2:np.array([1.,0.])}
        d={1:np.array([1.,0.]),2:np.array([.81,np.sqrt(1-.81**2)])}
        means={i:np.array([.01,.98,.01]) for i in f}
        obs={1:{1,2},2:{200,201}}
        groups,p,*_=automatic_groups(f,obs,means,.8,lambda i,j:True,d)
        self.assertEqual(p[0]["decision"],"BLOCKED_DEEP_FEATURE")
        groups,p,*_=automatic_groups(f,obs,means,.8,lambda i,j:True,d,.8)
        self.assertEqual(p[0]["decision"],"AUTO_MERGED")

    def test_threshold_075(self):
        f={1:np.array([1.,0.]),2:np.array([.77,np.sqrt(1-.77**2)])}
        means={i:np.array([.01,.98,.01]) for i in f}
        obs={1:{1,2},2:{200,201}}
        groups,p,*_=automatic_groups(f,obs,means,.75,lambda i,j:True,f,.75)
        self.assertEqual(p[0]["decision"],"AUTO_MERGED")
        groups,p,*_=automatic_groups(f,{1:{1,2},2:{2,3}},means,.75,lambda i,j:True,f,.75)
        self.assertEqual(p[0]["decision"],"BLOCKED_TEMPORAL_OVERLAP")

    def test_background_geometry_rejects_interior_only_matches(self):
        a=[40,40,60,60];b=[50,45,70,65]
        m=np.array([[1.,0,10],[0,1.,5],[0,0,1.]])
        x=np.array([[i,j] for i in range(42,60,3) for j in range(42,60,3)],dtype=np.float32)
        self.assertFalse(verify_geometry(a,b,m,x,x+[10,5],background_only=True))
        x=np.array([[i,j] for i in range(15,100,10) for j in range(15,100,10)],dtype=np.float32)
        self.assertTrue(verify_geometry(a,b,m,x,x+[10,5],background_only=True))
