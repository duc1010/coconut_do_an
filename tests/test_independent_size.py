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
