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

    def test_balanced_identity_fuses_deep_and_prefers_continuity(self):
        f={i:np.array([1.,0.]) for i in (1,2,3)}
        obs={1:{1,2},2:{4,5},3:{4,5}}
        means={i:np.array([0.,.8,.2]) for i in f}
        deep={1:np.array([1.,0.]),2:np.array([1.,0.]),3:np.array([0.,1.])}
        d,p,*_=automatic_groups(f,obs,means,.75,lambda i,j:(i,j)==(1,2),deep,balanced=True)
        self.assertEqual(d.find(1),d.find(2))
        self.assertNotEqual(d.find(1),d.find(3))

    def test_balanced_identity_no_covisible_merge(self):
        f={i:np.array([1.,0.]) for i in (1,2)}
        means={i:np.array([0.,.8,.2]) for i in f}
        d,p,*_=automatic_groups(f,{1:{1,2},2:{2,3}},means,.75,lambda i,j:True,f,balanced=True)
        self.assertEqual(len(d.member),2)
        self.assertEqual(p[0]["decision"],"BLOCKED_SAME_FRAME")

    def test_preserve_detector_box_and_suppress_ghost(self):
        from scripts.pipeline.stable_tracking import prioritize_observed
        m=motion(8)
        rs=[row(1,1,10),row(2,1,8),row(3,1,14)]
        result=stable_overlay(rs,m,8,.55,preserve_observed=True)
        for r,q in zip(rs,result):
            self.assertLessEqual(q["x1"],r["x1"])
            self.assertGreaterEqual(q["x2"],r["x2"])
        a=dict(row(3,1,10),overlay_type="OBSERVED")
        ghost=dict(row(3,2,11),overlay_type="INTERPOLATED",missed_frames=1,predicted=True)
        self.assertEqual(prioritize_observed([a,ghost]),[a])

    def test_adaptive_context_weak_outlier_only(self):
        from scripts.pipeline.bunch_context import refine
        def inv(g,m,y):
            return dict(global_id=g,final_class="mature_coconut" if m>y else "young_coconut",status="CONFIRMED",num_crops=12,prob_coconut_flower=0.,prob_mature_coconut=m,prob_young_coconut=y,class_confidence=max(m,y))
        rows=[inv("A",.92,.08),inv("B",.90,.10),inv("C",.40,.60)]
        pairs={k:dict(candidate_neighbor=True,broad_neighbor=True) for k in (("A","B"),("A","C"),("B","C"))}
        refined,audit=refine(rows,pairs,0.,1,.45,adaptive=True)
        self.assertEqual(refined[2]["final_class"],"mature_coconut")
        self.assertEqual(refined[2]["status"],"CONFIRMED_CONTEXT")
        rows[2]=inv("C",.08,.92)
        refined,audit=refine(rows,pairs,0.,1,.45,adaptive=True)
        self.assertEqual(refined[2]["final_class"],"young_coconut")

    def test_background_required_even_identical_appearance(self):
        f={i:np.array([1.,0.]) for i in (1,2)}
        obs={1:{1,2},2:{4,5}}
        means={i:np.array([0.,.9,.1]) for i in f}
        d,p,*_=automatic_groups(f,obs,means,.75,lambda i,j:True,f,balanced=True,background=lambda a,b,link:False)
        self.assertEqual(len(d.member),2)
        self.assertEqual(p[0]["decision"],"BLOCKED_UNVERIFIED_BACKGROUND")
        d,p,*_=automatic_groups(f,obs,means,.75,lambda i,j:True,f,balanced=True,background=lambda a,b,link:True)
        self.assertEqual(len(d.member),1)

    def test_bunch_consensus_corrects_confident_minority_not_separate_bunch(self):
        from scripts.pipeline.bunch_context import neighbor_pairs,bunch_consensus
        def inv(g,m,y):
            return dict(global_id=g,final_class="mature_coconut" if m>y else "young_coconut",status="CONFIRMED",num_crops=12,prob_coconut_flower=0.,prob_mature_coconut=m,prob_young_coconut=y,class_confidence=max(m,y))
        inventory=[inv("A",.99,.01),inv("B",.99,.01),inv("C",.10,.90),inv("D",.05,.95)]
        mapping={1:"A",2:"B",3:"C",4:"D"}
        obs=[]
        for fr in range(1,8):
            obs.extend([row(fr,1,10),row(fr,2,31),row(fr,3,20)|{"y1":31,"y2":51},row(fr,4,150)])
        pairs=neighbor_pairs(obs,mapping)
        refined,audit=bunch_consensus(inventory,pairs,obs,mapping)
        self.assertEqual(refined[2]["final_class"],"mature_coconut")
        self.assertEqual(refined[3]["final_class"],"young_coconut")
        self.assertEqual(len(refined),4)

    def test_forced_bunch_majority_overrides_high_score_small_fruit(self):
        from scripts.pipeline.bunch_context import force_bunch_majority
        def inv(g,m,y):
            return dict(global_id=g,final_class="mature_coconut" if m>y else "young_coconut",status="CONFIRMED",num_crops=12,prob_coconut_flower=0.,prob_mature_coconut=m,prob_young_coconut=y,class_confidence=max(m,y))
        items=[inv("A",.55,.45),inv("B",.56,.44),inv("C",.01,.99),inv("D",.01,.99)]
        mapping={1:"A",2:"B",3:"C",4:"D"}
        obs=[]
        for fr in range(1,4):
            obs.extend([row(fr,1,10),row(fr,2,31),row(fr,3,23)|{"x2":30,"y1":30,"y2":37},row(fr,4,150)])
        refined,audit=force_bunch_majority(items,{},obs,mapping)
        self.assertEqual(refined[2]["final_class"],"mature_coconut")
        self.assertEqual(refined[2]["prob_young_coconut"],.99)
        self.assertEqual(refined[2]["class_confidence"],.01)
        self.assertEqual(refined[3]["final_class"],"young_coconut")
        self.assertEqual(audit[2]["reason"],"CONTEXT_ASSISTED")

    def test_forced_majority_ignores_interpolation_and_ties(self):
        from scripts.pipeline.bunch_context import force_bunch_majority
        def inv(g,m,y):
            return dict(global_id=g,final_class="mature_coconut" if m>y else "young_coconut",status="CONFIRMED",num_crops=3,prob_coconut_flower=0.,prob_mature_coconut=m,prob_young_coconut=y,class_confidence=max(m,y))
        items=[inv("A",.9,.1),inv("B",.9,.1),inv("C",.1,.9),inv("D",.1,.9)]
        mapping={1:"A",2:"B",3:"C",4:"D"}
        obs=[]
        for fr in range(1,4):
            obs.extend([row(fr,1,10),row(fr,2,31),row(fr,3,10)|{"y1":31,"y2":51},row(fr,4,31)|{"y1":31,"y2":51}])
        refined,_=force_bunch_majority(items,{},obs,mapping)
        self.assertEqual([r["final_class"] for r in refined],[r["final_class"] for r in items])
        obs=[r for r in obs if r["track_id"]!=4]
        for r in obs:
            if r["track_id"]==3:r.update(predicted=True,missed_frames=1)
        refined,_=force_bunch_majority(items[:3],{},obs,mapping)
        self.assertEqual(refined[2]["final_class"],"young_coconut")

    def test_duplicate_overlap_exception_and_observation_dedup(self):
        from scripts.pipeline.duplicate_tracklets import DuplicateOverlap,unique_global_observations
        a=[row(fr,1,10) for fr in range(1,21)]
        b=[row(fr,2,12)|{"x2":25,"y1":12,"y2":25} for fr in range(18,42)]
        tracks={1:a,2:b}
        obs={t:{r["frame"] for r in seq} for t,seq in tracks.items()}
        f={t:np.array([1.,0.]) for t in tracks}
        means={t:np.array([0.,.1,.9]) for t in tracks}
        d,p,*_=automatic_groups(f,obs,means,.75,lambda i,j:False,f,balanced=True,background=lambda a,b,l:False,duplicate_overlap=DuplicateOverlap(tracks))
        self.assertEqual(len(d.member),1)
        self.assertEqual(p[0]["reason"],"verified_duplicate_overlap")
        kept,audit=unique_global_observations(a+b,{1:"G1",2:"G1"})
        self.assertEqual(len(kept),41)
        self.assertEqual(len(audit),3)
        self.assertTrue(all(r["kept_local_id"]==1 for r in audit))

    def test_duplicate_overlap_keeps_distinct_fruit(self):
        from scripts.pipeline.duplicate_tracklets import DuplicateOverlap
        a=[row(fr,1,10) for fr in range(1,21)]
        b=[row(fr,2,27) for fr in range(18,42)]
        tracks={1:a,2:b}
        obs={t:{r["frame"] for r in seq} for t,seq in tracks.items()}
        f={t:np.array([1.,0.]) for t in tracks}
        means={t:np.array([0.,.1,.9]) for t in tracks}
        d,p,*_=automatic_groups(f,obs,means,.75,lambda i,j:False,f,balanced=True,background=lambda a,b,l:True,duplicate_overlap=DuplicateOverlap(tracks))
        self.assertEqual(len(d.member),2)
        self.assertEqual(p[0]["decision"],"BLOCKED_SAME_FRAME")

    def test_duplicate_overlap_rejects_long_overlap(self):
        from scripts.pipeline.duplicate_tracklets import DuplicateOverlap
        a=[row(fr,1,10) for fr in range(1,21)]
        b=[row(fr,2,10) for fr in range(1,21)]
        self.assertFalse(DuplicateOverlap({1:a,2:b})(1,2,1.))

    def test_sparse_overlap_requires_motion_support(self):
        from scripts.pipeline.duplicate_tracklets import DuplicateOverlap
        long=[row(fr,1,10) for fr in list(range(1,21))+list(range(31,51))]
        short=[row(fr,2,14)|{"x2":26,"y1":14,"y2":26} for fr in range(20,30)]
        tracks={1:long,2:short}
        m={i:{"segment":0,"matrix":np.eye(3).tolist()} for i in range(1,51)}
        self.assertFalse(DuplicateOverlap(tracks)(1,2,.98))
        check=DuplicateOverlap(tracks,motion=m,sparse=True)
        self.assertTrue(check(1,2,.98))
        self.assertTrue(check.audit[1,2]["sparse_overlap_verified"])
        self.assertFalse(DuplicateOverlap(tracks,sparse=True)(1,2,.98))
        obs={t:{r["frame"] for r in seq} for t,seq in tracks.items()}
        f={t:np.array([1.,0.]) for t in tracks}
        means={t:np.array([0.,.9,.1]) for t in tracks}
        d,p,*_=automatic_groups(f,obs,means,.75,lambda i,j:False,f,balanced=True,background=lambda a,b,l:False,duplicate_overlap=check)
        self.assertEqual(len(d.member),1)

    def test_sparse_overlap_rejects_diverging_short_track(self):
        from scripts.pipeline.duplicate_tracklets import DuplicateOverlap
        long=[row(fr,1,10) for fr in list(range(1,21))+list(range(31,51))]
        short=[row(20,2,14)|{"x2":26,"y1":14,"y2":26}]
        short += [row(fr,2,70) for fr in range(21,30)]
        m={i:{"segment":0,"matrix":np.eye(3).tolist()} for i in range(1,51)}
        self.assertFalse(DuplicateOverlap({1:long,2:short},motion=m,sparse=True)(1,2,.99))

    def test_bracketed_short_track_repair_and_rival_guard(self):
        from scripts.pipeline.duplicate_tracklets import DuplicateOverlap
        # A stable long track has two drifting co-visible boxes, then a gap.
        # Short track ends at the long trajectory before the long ID resumes.
        long=[row(fr,1,10) for fr in list(range(1,21))+list(range(26,70))]
        long += [row(fr,1,0) for fr in (21,22)]
        short=[row(fr,2,16 if fr<25 else 10) for fr in range(21,26)]
        m={fr:{"segment":0,"matrix":np.eye(3).tolist()} for fr in range(1,70)}
        tracks={1:long,2:short}
        self.assertFalse(DuplicateOverlap(tracks,motion=m,sparse=True)(1,2,.84))
        check=DuplicateOverlap(tracks,motion=m,sparse=True,bracketed=True)
        self.assertTrue(check(1,2,.84))
        self.assertTrue(check.audit[1,2]["bracketed_verified"])
        self.assertFalse(DuplicateOverlap(tracks,motion=m,sparse=True,bracketed=True)(1,2,.79))
        # A third real object covering the short observations must veto.
        rival=[row(fr,3,16 if fr<25 else 10) for fr in range(21,26)]
        self.assertFalse(DuplicateOverlap({**tracks,3:rival},motion=m,sparse=True,bracketed=True)(1,2,.84))
        obs={t:{r["frame"] for r in seq} for t,seq in tracks.items()}
        f={1:np.array([1.,0.]),2:np.array([.84,np.sqrt(1-.84**2)])}
        means={1:np.array([0.,.9,.1]),2:np.array([0.,.2,.8])}
        d,p,*_=automatic_groups(f,obs,means,.75,lambda i,j:False,f,balanced=True,background=lambda a,b,l:False,duplicate_overlap=check)
        self.assertEqual(len(d.member),1)
        self.assertEqual(p[0]["decision"],"AUTO_MERGED")

    def test_bracketed_requires_missing_frames_and_valid_motion(self):
        from scripts.pipeline.duplicate_tracklets import DuplicateOverlap
        long=[row(fr,1,10) for fr in range(1,70)]
        short=[row(fr,2,10) for fr in range(21,26)]
        m={fr:{"segment":0,"matrix":np.eye(3).tolist()} for fr in range(1,70)}
        self.assertFalse(DuplicateOverlap({1:long,2:short},motion=m,sparse=True,bracketed=True)(1,2,.84))
        long=[r for r in long if r["frame"] not in (23,24,25)]
        for fr in range(26,70):m[fr]["segment"]=1
        self.assertFalse(DuplicateOverlap({1:long,2:short},motion=m,sparse=True,bracketed=True)(1,2,.84))
