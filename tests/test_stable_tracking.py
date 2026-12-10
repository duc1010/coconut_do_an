import unittest
import numpy as np
from scripts.pipeline.stable_tracking import deduplicate,endpoint_ok,stable_overlay,compensate_kalman
from web_backend.target_scope import validate_scope,region_at,inside_scope
from scripts.pipeline.auto_reid_yield import automatic_groups

def row(fr,tid,x):
    return dict(frame=fr,time_seconds=fr/30,track_id=tid,x1=x,y1=10,x2=x+20,y2=30,predicted=False,missed_frames=0)
def motion(n):
    return {i:{"segment":0,"matrix":[[1,0,i*2],[0,1,0],[0,0,1]]} for i in range(1,n+1)}
class V4Tests(unittest.TestCase):
    def test_scope(self):
        s=validate_scope([dict(t=0,x=0,y=0,w=.5,h=.5),dict(t=1,x=.5,y=0,w=.5,h=.5)])
        self.assertEqual(region_at(s,.5),(.25,0,.5,.5))
        self.assertTrue(inside_scope([30,10,40,20],region_at(s,.5),100,100))
        self.assertFalse(inside_scope([0,60,20,80],region_at(s,.5),100,100))
        with self.assertRaises(ValueError):validate_scope(s[:1])
    def test_duplicates(self):
        self.assertEqual(len(deduplicate([([0,0,20,20],.9),([1,1,20,20],.8),([23,0,40,20],.7)])),2)
    def test_motion_gap(self):
        m=motion(8)
        a,b=row(1,1,10),row(5,2,18)
        self.assertTrue(endpoint_ok(a,b,m))
        self.assertFalse(endpoint_ok(a,row(5,2,150),m))
        result=stable_overlay([a,b],m,8,.55,{1:"G1",2:"G1"})
        self.assertEqual([r["frame"] for r in result],[1,2,3,4,5])
        self.assertEqual(sum(r["predicted"] for r in result),3)
        m[5]["segment"]=1
        self.assertEqual(len(stable_overlay([a,b],m,8,.55,{1:"G1",2:"G1"})),2)
    def test_kalman_camera_compensation(self):
        mu=np.array([10.,20.,1.,30.,2.,3.,0.,0.])
        cov=np.eye(8)
        m=np.array([[1,0,8],[0,1,-5],[0,0,1]])
        new,c=compensate_kalman(mu,cov,m)
        np.testing.assert_allclose(new,[18,15,1,30,2,3,0,0])
        self.assertTrue(np.all(np.linalg.eigvalsh(c)>0))
    def test_ambiguous_reid(self):
        f={i:np.array([1.,0.]) for i in (1,2,3)}
        obs={1:{1,2},2:{4,5},3:{4,5}}
        means={i:np.array([.01,.98,.01]) for i in f}
        d,p,*_=automatic_groups(f,obs,means,.9,lambda i,j:True,f)
        self.assertEqual(len(d.member),3)
        self.assertIn("BLOCKED_AMBIGUOUS_MATCH",[x["decision"] for x in p])
    def test_reid_gates(self):
        f={1:np.array([1.,0.]),2:np.array([1.,0.])}
        obs={1:{1,2},2:{4,5}}
        means={i:np.array([.01,.98,.01]) for i in f}
        d,p,*_=automatic_groups(f,obs,means,.9,lambda i,j:False,f)
        self.assertEqual(len(d.member),2)
        self.assertEqual(p[0]["decision"],"BLOCKED_SPATIAL_MOTION")
        d,p,*_=automatic_groups(f,obs,means,.9,lambda i,j:True,{1:f[1],2:np.array([0.,1.])})
        self.assertEqual(p[0]["decision"],"BLOCKED_DEEP_FEATURE")
        d,p,*_=automatic_groups(f,obs,means,.9,lambda i,j:True,f)
        self.assertEqual(len(d.member),1)

    def test_relaxed_reid_actual_frame_intersection(self):
        f={i:np.array([1.,0.]) for i in (1,2,3)}
        obs={1:{1,3},2:{2,4},3:{4,5}}
        means={1:np.array([0.,1.,0.]),2:np.array([0.,0.,1.]),3:np.array([0.,1.,0.])}
        d,p,*_=automatic_groups(f,obs,means,.75,lambda i,j:False,{},relaxed=True)
        self.assertEqual(len(d.member),2)
        self.assertEqual(d.find(1),d.find(2))
        self.assertNotEqual(d.find(2),d.find(3))
        self.assertIn("BLOCKED_SAME_FRAME",[x["decision"] for x in p])
        for members in d.member.values():
            seen=set()
            for tid in members:
                self.assertFalse(seen & obs[tid])
                seen |= obs[tid]

    def test_relaxed_reid_chain_and_similarity_floor(self):
        f={i:np.array([np.cos(a),np.sin(a)]) for i,a in enumerate(np.deg2rad([0,35,70,180]),1)}
        obs={i:{i} for i in f}
        means={i:np.array([0.,1.,0.]) for i in f}
        d,p,*_=automatic_groups(f,obs,means,.75,relaxed=True)
        self.assertEqual(d.find(1),d.find(3))
        self.assertNotEqual(d.find(1),d.find(4))
        self.assertEqual(len(d.member),2)

    def test_argmax_vote_without_rejection(self):
        from scripts.pipeline.global_reid_yield import global_vote
        preds={1:[{"prob":np.array([0.,.502425,.497575])}]}
        self.assertEqual(global_vote(preds,{1},3,.60)[2],"INSUFFICIENT_CROPS")
        self.assertEqual(global_vote(preds,{1},1,0.)[1:3],("mature_coconut","CONFIRMED"))
