"""Optional conservative contextual maturity voting; NOT bunch detection or Re-ID.

Only actual, co-visible, distinct Global IDs provide evidence. Nearby fruit
are candidate neighbors, not verified members of the same physical bunch.
Never merge identities, relabel flowers, overwrite confident predictions,
or propagate changes recursively. All original inventory and counts are saved.
"""
from collections import defaultdict, Counter
from itertools import combinations
from statistics import median
import csv
import json
import math
import shutil
from pathlib import Path

CLASSES=("coconut_flower","mature_coconut","young_coconut")
FRUITS=CLASSES[1:]
PCOLS=tuple("prob_"+c for c in CLASSES)


def read(path):
    with path.open(newline="",encoding="utf-8-sig") as f:
        rd=csv.DictReader(f)
        return list(rd.fieldnames or []),list(rd)


def write(path,fields,rows):
    with path.open("x",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def box(row):
    a,b,c,d=(float(row[k]) for k in ("x1","y1","x2","y2"))
    if not all(map(math.isfinite,(a,b,c,d))) or c<=a or d<=b:
        return None
    return a,b,c,d


def geometry(a,b):
    aa=(a[2]-a[0])*(a[3]-a[1])
    ab=(b[2]-b[0])*(b[3]-b[1])
    dist=math.hypot((a[0]+a[2]-b[0]-b[2])/2,(a[1]+a[3]-b[1]-b[3])/2)
    scale=(math.sqrt(aa)+math.sqrt(ab))/2
    inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return dist/scale, math.sqrt(min(aa,ab)/max(aa,ab)), inter/(aa+ab-inter)


def neighbor_pairs(observed,mapping,minimum_frames=5):
    byframe=defaultdict(dict)
    for r in observed:
        if str(r["predicted"]).lower()!="false" or int(r["missed_frames"])!=0:
            continue
        gid=mapping.get(int(r["track_id"]))
        rect=box(r)
        if gid and rect:
            fr=int(r["frame"])
            if gid in byframe[fr]:
                raise ValueError("Global ID appears twice in the same confirmed frame: "+gid)
            byframe[fr][gid]=rect
    samples=defaultdict(list)
    for frame in byframe.values():
        for a,b in combinations(sorted(frame),2):
            samples[a,b].append(geometry(frame[a],frame[b]))
    pairs={}
    for key,vals in samples.items():
        distances=[v[0] for v in vals]
        med=median(distances)
        mad=median(abs(v-med) for v in distances)
        broad=sum(d<=2.5 and overlap<=.25 for d,ratio,overlap in vals)/len(vals)
        near=sum(d<=1.8 and ratio>=.65 and overlap<=.25 for d,ratio,overlap in vals)/len(vals)
        pairs[key]=dict(global_id_a=key[0],global_id_b=key[1],co_visible_frames=len(vals),
            median_normalized_distance=round(med,6),distance_mad=round(mad,6),
            similar_size_near_fraction=round(near,6),broad_near_fraction=round(broad,6),
            candidate_neighbor=len(vals)>=minimum_frames and near>=.8 and mad<=.35,
            broad_neighbor=len(vals)>=minimum_frames and broad>=.6,
            compact_fraction=round(sum(d<=1.65 and ratio>=.55 and overlap<=.35 for d,ratio,overlap in vals)/len(vals),6))
    return pairs


def refine(inventory,pairs,class_threshold=.60,min_crops=3,context_weight=.45,adaptive=False):
    if not math.isfinite(context_weight) or not 0<=context_weight<=.5:
        raise ValueError("Context weight must be in [0,0.5]")
    original={r["global_id"]:dict(r) for r in inventory}
    result={g:dict(r) for g,r in original.items()}
    def pair(a,b):
        return pairs.get(tuple(sorted((a,b))),{})
    def p(r,c):
        return float(r["prob_"+c])
    def anchor(r):
        c=r["final_class"]
        return (r["status"].startswith("CONFIRMED") and c in FRUITS
                and int(r["num_crops"])>=(max(3,min_crops) if adaptive else min_crops) and p(r,c)>=(.80 if adaptive else .85)
                and p(r,CLASSES[0])<=.10)
    anchors={g:r for g,r in original.items() if anchor(r)}
    audit=[]
    for gid,r in original.items():
        close={g:a for g,a in anchors.items() if g!=gid and pair(gid,g).get("candidate_neighbor")}
        nearby={g:a for g,a in anchors.items() if g!=gid and pair(gid,g).get("broad_neighbor")}
        nearby_classes={a["final_class"] for a in nearby.values()}
        current=r["final_class"]
        proposed=""
        reason="UNCHANGED"
        support=[]
        if len(nearby_classes)>1:
            reason="MIXED_MATURITY_NEIGHBORS"
        elif current==CLASSES[0] or p(r,CLASSES[0])>.15:
            reason="FLOWER_GUARD"
        elif (not (current in FRUITS and p(r,current)<=.75 and int(r["num_crops"])>=3) if adaptive else (r["status"]!="LOW_CLASS_CONFIDENCE" or int(r["num_crops"])<min_crops)):
            reason="PRESERVE_ORIGINAL_OR_INSUFFICIENT_EVIDENCE"
            if anchor(r) and nearby_classes and current not in nearby_classes:
                reason="STRONG_CLASS_CONFLICT_REVIEW"
        elif len(close)<2:
            reason="INSUFFICIENT_NEIGHBORS"
        else:
            # Require two agreeing anchors which are also neighbors of each other.
            clique=[(a,b) for a,b in combinations(sorted(close),2)
                    if close[a]["final_class"]==close[b]["final_class"]
                    and pair(a,b).get("candidate_neighbor")]
            if not clique:
                reason="NO_MUTUAL_NEIGHBOR_SUPPORT"
            else:
                proposed=close[clique[0][0]]["final_class"]
                support=sorted(set(x for ab in clique if close[ab[0]]["final_class"]==proposed for x in ab))
                if nearby_classes!={proposed}:
                    reason="CONFLICTING_NEIGHBOR_EVIDENCE"
                else:
                    # Blend classifier probabilities with neighbor evidence; do not
                    # invent calibrated probability or change the original CSV.
                    probs={c:(1-context_weight)*p(r,c)+context_weight*sum(p(close[g],c) for g in support)/len(support) for c in CLASSES}
                    if (adaptive and current==proposed):
                        reason="ALREADY_AGREES_WITH_CONTEXT"
                    elif max(probs,key=probs.get)!=proposed or probs[proposed]<max(.60 if adaptive else 0.,class_threshold):
                        reason="CONTEXT_SCORE_BELOW_THRESHOLD"
                    else:
                        result[gid].update({ "prob_"+c:round(probs[c],6) for c in CLASSES})
                        result[gid].update(final_class=proposed,status="CONFIRMED_CONTEXT",
                                           class_confidence=round(probs[proposed],6))
                        reason="CONTEXT_ASSISTED"
        audit.append(dict(global_id=gid,before_class=current,before_status=r["status"],
            after_class=result[gid]["final_class"],after_status=result[gid]["status"],
            proposed_class=proposed,support_ids="|".join(support),
            nearby_anchor_ids="|".join(sorted(nearby)),reason=reason))
    return list(result.values()),audit


def bunch_consensus(inventory,pairs,observed,mapping):
    """Compact co-visible fruit cliques; not a trained bunch detector."""
    original={r["global_id"]:dict(r) for r in inventory}
    result={g:dict(r) for g,r in original.items()}
    frames=defaultdict(set)
    for r in observed:
        if str(r["predicted"]).lower()=="false" and int(r["missed_frames"])==0:
            gid=mapping.get(int(r["track_id"]))
            if gid:frames[gid].add(int(r["frame"]))
    eligible={g for g,r in original.items() if r["final_class"] in FRUITS
              and float(r["prob_coconut_flower"])<=.20 and frames[g]}
    groups=[{g} for g in sorted(eligible)]
    def edge(a,b):
        p=pairs.get(tuple(sorted((a,b))),{})
        return p.get("co_visible_frames",0)>=5 and p.get("compact_fraction",0)>=.80 and p.get("distance_mad",1)<=.35
    def can_join(a,b):
        return (all(edge(x,y) for x in a for y in b) and
                len(set.intersection(*(frames[g] for g in a|b)))>=5)
    # Complete-link compactness: do not join separate clusters via one bridge.
    while True:
        best=None
        for i,a in enumerate(groups):
            for j in range(i+1,len(groups)):
                b=groups[j]
                if not can_join(a,b):continue
                dist=max(pairs[tuple(sorted((x,y)))]["median_normalized_distance"] for x in a for y in b)
                cand=(dist,i,j)
                if best is None or cand<best:best=cand
        if best is None:break
        _,i,j=best
        groups[i]|=groups[j]
        groups.pop(j)
    by_id={}
    for number,group in enumerate(groups,1):
        counts=Counter(original[g]["final_class"] for g in sorted(group))
        proposed,n=counts.most_common(1)[0]
        probs={c:sum(float(original[g]["prob_"+c]) for g in sorted(group))/len(group) for c in CLASSES}
        ok=len(group)>=3 and n*3>=len(group)*2 and max(probs,key=probs.get)==proposed and probs[proposed]>=.55
        for g in group:
            by_id[g]=(f"B{number:05d}",sorted(group),proposed,ok)
            if ok and original[g]["final_class"]!=proposed:
                result[g].update({"prob_"+c:round(probs[c],6) for c in CLASSES})
                result[g].update(final_class=proposed,status="CONFIRMED_CONTEXT",class_confidence=round(probs[proposed],6))
    audit=[]
    for g,r in original.items():
        bid,group,proposed,ok=by_id.get(g,("",[],"",False))
        reason=("CONTEXT_ASSISTED" if result[g]["final_class"]!=r["final_class"] else
                "BUNCH_CONSENSUS_AGREES" if ok else "BUNCH_EVIDENCE_INSUFFICIENT" if g in eligible else "FLOWER_GUARD")
        audit.append(dict(global_id=g,before_class=r["final_class"],before_status=r["status"],
            after_class=result[g]["final_class"],after_status=result[g]["status"],proposed_class=proposed,
            support_ids="|".join(x for x in group if x!=g),nearby_anchor_ids="|".join(x for x in group if x!=g),
            reason=reason,bunch_id=bid))
    return list(result.values()),audit


def force_bunch_majority(inventory,pairs,observed,mapping,stable_broad=False):
    """Aggressive local majority override, using real observations only.

    A minority fruit may be small or partially hidden. It need not have a
    comparable bbox size or low classifier confidence. Require two distinct
    mutually close supporting fruit and joint observed frames. No recursive
    relabeling, no identity merge, no whole-tree or flower override.
    """
    original={r["global_id"]:dict(r) for r in inventory}
    result={g:dict(r) for g,r in original.items()}
    frames=defaultdict(dict)
    for r in observed:
        if str(r["predicted"]).lower()!="false" or int(r["missed_frames"])!=0:continue
        gid=mapping.get(int(r["track_id"]))
        rect=box(r)
        if gid in original and rect is not None:frames[gid][int(r["frame"])]=rect
    eligible={g for g,r in original.items() if r["final_class"] in FRUITS
              and float(r["prob_coconut_flower"])<=.20}
    def near(a,b):
        aw,ah=a[2]-a[0],a[3]-a[1]
        bw,bh=b[2]-b[0],b[3]-b[1]
        scale=max(math.sqrt(aw*ah),math.sqrt(bw*bh))
        dist=math.hypot((a[0]+a[2]-b[0]-b[2])/2,(a[1]+a[3]-b[1]-b[3])/2)
        return dist<=1.65*scale and geometry(a,b)[2]<=.70
    evidence=defaultdict(set)
    for a,b in combinations(sorted(eligible),2):
        shared=frames[a].keys()&frames[b].keys()
        close={fr for fr in shared if near(frames[a][fr],frames[b][fr])}
        if stable_broad:
            # Stable broader neighbors support a partially occluded fruit,
            # but require repeated observations and stable normalized distance.
            pair=pairs.get((a,b),{})
            if (len(shared)>=5 and float(pair.get("broad_near_fraction",0))>=.80
                and float(pair.get("distance_mad",1))<=.25):
                close|={fr for fr in shared if geometry(frames[a][fr],frames[b][fr])[0]<=2.5
                        and geometry(frames[a][fr],frames[b][fr])[2]<=.25}
        if len(close)>=2 and len(close)>=.60*len(shared):
            evidence[a,b]=close
    def edge(a,b):return evidence.get(tuple(sorted((a,b))),set())
    audit=[]
    for g,r in original.items():
        current=r["final_class"]
        proposed=""
        support=[]
        reason="FLOWER_GUARD" if g not in eligible else "BUNCH_EVIDENCE_INSUFFICIENT"
        if g in eligible:
            neighbors=sorted(h for h in eligible if h!=g and edge(g,h))
            # Include the target's original vote; do not use any new labels.
            counts=Counter(original[h]["final_class"] for h in [g,*neighbors])
            proposed,n=counts.most_common(1)[0]
            if n*2<=len(neighbors)+1:
                reason="BUNCH_TIE_PRESERVED"
            elif proposed==current:
                reason="BUNCH_MAJORITY_AGREES"
            else:
                anchors=[h for h in neighbors if original[h]["final_class"]==proposed]
                # Pair of supporters must be close to each other AND to the
                # target in the same actual frames, not just at different times.
                valid=[(a,b) for a,b in combinations(anchors,2)
                       if len(edge(g,a)&edge(g,b)&edge(a,b))>=2]
                support=sorted({h for ab in valid for h in ab})
                if valid:
                    # Rule-based override: retain the original model scores,
                    # show the original score of the chosen class, not 100%.
                    result[g].update(final_class=proposed,status="CONFIRMED_CONTEXT",
                                     class_confidence=float(r["prob_"+proposed]))
                    reason="CONTEXT_ASSISTED"
                else:
                    reason="BUNCH_NO_JOINT_SUPPORT"
        audit.append(dict(global_id=g,before_class=current,before_status=r["status"],
            after_class=result[g]["final_class"],after_status=result[g]["status"],
            proposed_class=proposed,support_ids="|".join(support),
            nearby_anchor_ids="|".join(support),reason=reason,bunch_id=""))
    return list(result.values()),audit


def apply_context(out,observed,class_threshold=.60,min_crops=3,context_weight=.45,adaptive=False,consensus=False,force_majority=False,stable_broad=False,maturity_run=None,temporal_maturity=False,independent_size=False,exclude_nearby_size_refs=False,bunch_first_size=False):
    out=Path(out)
    fields,inventory=read(out/"global_inventory.csv")
    _,mapping_rows=read(out/"global_id_mapping.csv")
    mapping={int(r["local_track_id"]):r["global_id"] for r in mapping_rows}
    # New size-only mode deliberately does not evaluate neighbor relations.
    pairs={} if independent_size else neighbor_pairs(observed,mapping)
    if maturity_run is not None:
        from .maturity_evidence import context_refine,quality_index
        _,q=read(Path(maturity_run)/'crops'/'crop_quality.csv') if inventory else ([],[])
        meta=json.loads((Path(maturity_run)/'video_metadata.json').read_text(encoding='utf-8'))
        motion=None
        if temporal_maturity:
            motion_file=Path(maturity_run)/"tracking"/"camera_motion.json"
            motion={int(k):v for k,v in json.loads(motion_file.read_text(encoding="utf-8")).items()} if motion_file.is_file() else {}
        if independent_size:
            from .independent_size import independent_refine
            refined,audit,detail=independent_refine(inventory,observed,mapping,quality_index(q),meta['width'],meta['height'],exclude_nearby=exclude_nearby_size_refs,bunch_first=bunch_first_size)
            (out/'independent_size_audit.json').write_text(json.dumps(detail,indent=2),encoding='utf-8')
        else:
            refined,audit,detail=context_refine(inventory,observed,mapping,quality_index(q),meta['width'],meta['height'],motion=motion)
        (out/'maturity_context_evidence.json').write_text(json.dumps(detail,indent=2),encoding='utf-8')
    elif force_majority:refined,audit=force_bunch_majority(inventory,pairs,observed,mapping,stable_broad=stable_broad)
    elif consensus:refined,audit=bunch_consensus(inventory,pairs,observed,mapping)
    else:refined,audit=refine(inventory,pairs,class_threshold,min_crops,context_weight,adaptive=adaptive)
    pair_fields=["global_id_a","global_id_b","co_visible_frames","median_normalized_distance",
        "distance_mad","similar_size_near_fraction","broad_near_fraction","candidate_neighbor","broad_neighbor","compact_fraction"]
    audit_fields=["global_id","before_class","before_status","after_class","after_status",
                  "proposed_class","support_ids","nearby_anchor_ids","reason"]
    if consensus or force_majority or maturity_run is not None:audit_fields.append("bunch_id")
    write(out/"bunch_context_pairs.csv",pair_fields,pairs.values())
    write(out/"bunch_context_audit.csv",audit_fields,audit)
    for fname in ("global_inventory.csv","yield_summary.csv","yield_summary.json"):
        p=out/fname
        shutil.copy2(p,out/(p.stem+"_before_context"+p.suffix))
    # Same Global IDs and mapping; only maturity labels of eligible uncertain
    # fruit may change. Original probabilities remain in the backup.
    tmp=out/"global_inventory_context.tmp"
    write(tmp,fields,refined)
    tmp.replace(out/"global_inventory.csv")
    summary=json.loads((out/"yield_summary.json").read_text(encoding="utf-8"))
    count=Counter(r["final_class"] for r in refined if r["status"].startswith("CONFIRMED") and r["final_class"] in CLASSES)
    changed=sum(r["before_class"]!=r["after_class"] for r in audit)
    bunch_changed=sum(r["reason"]=="BUNCH_JOINT_CONSENSUS" for r in audit) if bunch_first_size else 0
    summary.update(mature_coconut_unique=count[FRUITS[0]],young_coconut_unique=count[FRUITS[1]],
        coconut_flower_structures_unique=count[CLASSES[0]],
        uncertain_global_ids=len(refined)-sum(count.values()),
        visible_fruit_inventory=count[FRUITS[0]]+count[FRUITS[1]],
        harvest_1_to_2_months_nominal_fruits=count[FRUITS[0]],
        harvest_3_to_4_months_nominal_fruits=count[FRUITS[1]],
        bunch_context_enabled=not independent_size or bunch_first_size,bunch_context_assisted_ids=bunch_changed if independent_size else changed,bunch_context_weight=context_weight,
        adaptive_maturity_context=adaptive and not independent_size,bunch_consensus=consensus and maturity_run is None,force_bunch_majority=force_majority and maturity_run is None,
        maturity_evidence=maturity_run is not None,temporal_maturity=temporal_maturity and not independent_size,
        independent_size=independent_size,independent_size_assisted_ids=changed-bunch_changed if independent_size else 0,
        exclude_nearby_size_refs=exclude_nearby_size_refs,bunch_first_size=bunch_first_size,
        method_note=summary.get("method_note","")+((" Bunch candidate consensus first, independent video-wide size for other fruit; no flower relation. Experimental, not calibrated maturity." if bunch_first_size else " Video-wide apparent size heuristic, not physical size or calibrated maturity; no neighbor class vote or flower relation used.") if independent_size else " Contextual maturity scores are heuristic, not calibrated; candidate neighbors are not verified bunches."))
    if independent_size and exclude_nearby_size_refs:summary["method_note"]+=" Nearby observed mature references are excluded from size comparisons. Non-co-visible references have unknown physical separation."
    if maturity_run is not None and not independent_size:summary["method_note"]+=" Quality-weighted crop scores and relative size/flower evidence are experimental proxies; context overrides retain weighted probabilities. No physical size, depth, or bunch membership is verified."
    if force_majority and maturity_run is None:summary["method_note"]+=" Majority-overridden labels retain original classifier probabilities and selected-class score; no calibrated confidence implied."
    tmp=out/"yield_summary_context.tmp"
    write(tmp,list(summary),[summary])
    tmp.replace(out/"yield_summary.csv")
    (out/"yield_summary.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding="utf-8")
    print(f"BUNCH CONTEXT: {changed} assisted IDs; Global ID count unchanged ({len(refined)})",flush=True)
    return changed
