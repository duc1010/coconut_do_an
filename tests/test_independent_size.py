import unittest
from scripts.pipeline.independent_size import independent_refine
from scripts.pipeline.maturity_evidence import quality_index

def inv(g,m,y,f=0.):
    c=max(zip((m,y,f),("mature_coconut","young_coconut","coconut_flower")))[1]
    return dict(global_id=g,final_class=c,status="CONFIRMED",num_crops=12,
        prob_mature_coconut=m,prob_young_coconut=y,prob_coconut_flower=f,class_confidence=max(m,y,f))

def row(fr,tid,s,x=10):
    return dict(frame=fr,track_id=tid,x1=x,y1=10,x2=x+s,y2=10+s,
        predicted=False,missed_frames=0,quality_score=.9,boundary_clipped=0)

class IndependentSizeTests(unittest.TestCase):
    def test_non_covisible_independent_size(self):
        items=[inv("A",.85,.15),inv("B",.99,.01),inv("C",.98,.02),inv("D",.1,.9),inv("F",0.,0.,1.)]
        obs=[]
        for tid,s,start in [(1,90,1),(2,100,20),(3,100,40),(4,110,60),(5,5,80)]:
            obs += [row(fr,tid,s,x=300 if tid==1 else 10) for fr in range(start,start+8)]
        mapping={1:"A",2:"B",3:"C",4:"D",5:"F"}
        result,audit,detail=independent_refine(items,obs,mapping,quality_index(obs),600,600)
        self.assertEqual([r["final_class"] for r in result],["young_coconut","mature_coconut","mature_coconut","mature_coconut","coconut_flower"])
        self.assertAlmostEqual(detail[0]["relative_size"],.9)
        self.assertEqual(result[0]["prob_young_coconut"],.15)
        self.assertEqual(audit[0]["nearby_anchor_ids"],"")
        without=[r for r in obs if r["track_id"]!=5]
        result2,_,_=independent_refine(items[:-1],without,mapping,quality_index(without),600,600)
        self.assertEqual(result2,result[:-1])

    def test_missing_reference_and_invalid_observations_preserve(self):
        items=[inv("A",.85,.15),inv("B",.99,.01),inv("C",.98,.02)]
        obs=[row(fr,tid,s) for tid,s in [(1,50),(2,100),(3,100)] for fr in range(1,8)]
        for r in obs:
            if r["track_id"]==3:r["predicted"]=True
        result,audit,_=independent_refine(items,obs,{1:"A",2:"B",3:"C"},quality_index(obs),600,600)
        self.assertEqual(result,items)
        self.assertEqual(audit[0]["reason"],"SIZE_INSUFFICIENT_MATURE_REFERENCES")

    def test_nearby_references_excluded_but_other_frames_allowed(self):
        items=[inv("A",.85,.15),inv("B",.58,.42),inv("C",.99,.01),inv("D",.98,.02)]
        obs=[row(fr,1,80,x=300) for fr in range(1,9)]
        for fr in range(20,28):
            obs += [row(fr,2,70,x=120),row(fr,3,100,x=10),row(fr,4,100,x=210)]
        mapping={1:"A",2:"B",3:"C",4:"D"}
        result,audit,detail=independent_refine(items,obs,mapping,quality_index(obs),600,600,exclude_nearby=True)
        self.assertEqual([r["final_class"] for r in result],["young_coconut","mature_coconut","mature_coconut","mature_coconut"])
        self.assertEqual(detail[1]["excluded_nearby_reference_ids"],["C","D"])
        self.assertEqual(audit[1]["reason"],"SIZE_NEARBY_REFERENCES_EXCLUDED")
        self.assertEqual(detail[0]["reference_ids"],["C","D"])
        self.assertEqual(detail[0]["reference_proximity"][0]["shared_frames"],0)
        self.assertIsNone(detail[1]["relative_size"])

    def test_nearby_filter_does_not_vote_class(self):
        items=[inv("A",.1,.9),inv("B",.99,.01),inv("C",.98,.02)]
        obs=[r for fr in range(1,9) for r in (row(fr,1,70,x=120),row(fr,2,100,x=10),row(fr,3,100,x=210))]
        result,audit,detail=independent_refine(items,obs,{1:"A",2:"B",3:"C"},quality_index(obs),600,600,exclude_nearby=True)
        self.assertEqual(result[0]["final_class"],"young_coconut")
        self.assertEqual(audit[0]["reason"],"SIZE_NEARBY_REFERENCES_EXCLUDED")

    def test_bunch_first_corrects_minority_without_size_and_keeps_isolated(self):
        items=[inv("A",.85,.15),inv("B",.2,.8),inv("C",.99,.01),inv("D",.98,.02)]
        obs=[row(fr,1,80,x=300) for fr in range(1,9)]
        for fr in range(20,28):
            obs += [row(fr,2,70,x=120),row(fr,3,100,x=10),row(fr,4,100,x=210)]
        result,audit,detail=independent_refine(items,obs,{1:"A",2:"B",3:"C",4:"D"},quality_index(obs),600,600,exclude_nearby=True,bunch_first=True)
        self.assertEqual([r["final_class"] for r in result],["young_coconut","mature_coconut","mature_coconut","mature_coconut"])
        self.assertEqual(audit[1]["reason"],"BUNCH_JOINT_CONSENSUS")
        self.assertEqual(detail[1]["bunch_evidence"]["support_ids"],["C","D"])
        self.assertFalse(detail[1]["size_rule_applied"])
        self.assertEqual(result[1]["class_confidence"],.2)

    def test_bunch_first_needs_joint_frames_not_chain(self):
        items=[inv("A",.2,.8),inv("B",.99,.01),inv("C",.98,.02)]
        obs=[row(fr,1,70,x=120) for fr in range(1,17)]
        obs += [row(fr,2,100,x=10) for fr in range(1,9)]
        obs += [row(fr,3,100,x=210) for fr in range(9,17)]
        result,audit,detail=independent_refine(items,obs,{1:"A",2:"B",3:"C"},quality_index(obs),600,600,exclude_nearby=True,bunch_first=True)
        self.assertEqual(result[0]["final_class"],"young_coconut")
        self.assertIsNone(detail[0]["bunch_evidence"])
