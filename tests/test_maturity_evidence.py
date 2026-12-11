import unittest
import numpy as np
from scripts.pipeline.maturity_evidence import quality_weighted_vote,context_refine,quality_index

def row(fr,tid,x,y,w,h,q=.9):
    return dict(frame=fr,track_id=tid,x1=x,y1=y,x2=x+w,y2=y+h,predicted=False,missed_frames=0,quality_score=q,boundary_clipped=0)

def inv(g,m,y,f=0.):
    p=[f,m,y];c=["coconut_flower","mature_coconut","young_coconut"][int(np.argmax(p))]
    return dict(global_id=g,final_class=c,status="CONFIRMED",num_crops=12,prob_coconut_flower=f,prob_mature_coconut=m,prob_young_coconut=y,class_confidence=max(p))

class MaturityEvidenceTests(unittest.TestCase):
    def test_vote_quality_and_duplicate_frame(self):
        preds={1:[dict(frame=1,prob=np.array([0.,.9,.1])),dict(frame=2,prob=np.array([0.,.9,.1]))],2:[dict(frame=1,prob=np.array([0.,.01,.99]))]}
        q=quality_index([row(1,1,10,10,20,20),row(2,1,10,10,20,20),row(1,2,10,10,10,10,.1)])
        n,c,s,p,a=quality_weighted_vote(preds,[1,2],q,1,0.)
        self.assertEqual(n,2)
        self.assertEqual(c,"mature_coconut")
        self.assertAlmostEqual(p[1],.9)
        self.assertEqual(sum(r["selected"] for r in a),2)

    def test_small_near_flower_override_and_preserve_others(self):
        invs=[inv("A",.82,.18),inv("B",.99,.01),inv("C",.99,.01),inv("F",.005,.005,.99)]
        obs=[]
        for fr in range(1,9):
            obs += [row(fr,1,70,60,30,30),row(fr,2,125,120,70,70),
                    row(fr,3,205,120,70,70),row(fr,4,65,12,40,45)]
        mapping={1:"A",2:"B",3:"C",4:"F"}
        result,audit,detail=context_refine(invs,obs,mapping,quality_index(obs),400,400)
        self.assertEqual(result[0]["final_class"],"young_coconut")
        self.assertEqual(result[0]["prob_young_coconut"],.18)
        self.assertEqual(result[3]["final_class"],"coconut_flower")
        self.assertTrue(detail[0]["young_context_supported"])
        no_flower=[r for r in obs if r["track_id"]!=4]
        result,audit,detail=context_refine(invs,no_flower,mapping,quality_index(no_flower),400,400)
        self.assertEqual(result[0]["final_class"],"mature_coconut")

    def test_no_co_visible_reference_no_override(self):
        invs=[inv("A",.82,.18),inv("B",.99,.01),inv("C",.99,.01),inv("F",.005,.005,.99)]
        obs=[row(fr,1,70,60,30,30) for fr in range(1,8)]+[row(fr,2,125,120,70,70) for fr in range(20,28)]
        result,audit,detail=context_refine(invs,obs,{1:"A",2:"B",3:"C",4:"F"},quality_index(obs),400,400)
        self.assertEqual(result[0]["final_class"],"mature_coconut")

    def test_temporal_size_and_independent_flower(self):
        invs=[inv("A",.85,.15),inv("B",.99,.01),inv("C",.99,.01),inv("F",.005,.005,.99)]
        obs=[]
        for fr in range(1,9):
            obs += [row(fr,1,70,60,30,30),row(fr,4,65,12,40,45)]
        for fr in range(10,18):
            obs += [row(fr,2,125,120,70,70),row(fr,3,205,120,70,70)]
        m={fr:dict(segment=0,matrix=np.eye(3).tolist()) for fr in range(1,18)}
        mapping={1:"A",2:"B",3:"C",4:"F"}
        result,audit,detail=context_refine(invs,obs,mapping,quality_index(obs),400,400,motion=m)
        self.assertEqual(result[0]["final_class"],"young_coconut")
        self.assertEqual(detail[0]["direct_size_frames"],0)
        self.assertEqual(detail[0]["temporal_size_frames"],8)
        self.assertEqual(detail[0]["independent_flower_frames"],8)
        self.assertAlmostEqual(detail[0]["relative_size_median"],30/70)
        # Separate camera segments cannot supply cross-frame size evidence.
        for fr in range(10,18):m[fr]["segment"]=1
        result,audit,detail=context_refine(invs,obs,mapping,quality_index(obs),400,400,motion=m)
        self.assertEqual(result[0]["final_class"],"mature_coconut")
        self.assertTrue(detail[0]["independent_flower_supported"])
        self.assertEqual(detail[0]["temporal_size_frames"],0)

    def test_temporal_flower_alone_not_enough(self):
        invs=[inv("A",.85,.15),inv("F",.005,.005,.99)]
        obs=[r for fr in range(1,9) for r in (row(fr,1,70,60,30,30),row(fr,2,65,12,40,45))]
        result,audit,detail=context_refine(invs,obs,{1:"A",2:"F"},quality_index(obs),400,400,motion={})
        self.assertEqual(result[0]["final_class"],"mature_coconut")
        self.assertEqual(audit[0]["reason"],"MATURITY_EVIDENCE_INSUFFICIENT")
        self.assertTrue(detail[0]["independent_flower_supported"])
