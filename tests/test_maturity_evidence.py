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
