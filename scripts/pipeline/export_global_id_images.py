"""Export evidence crops for every inventory Global ID, without model inference."""
import argparse
import csv
import html
import math
import re
import shutil
from collections import defaultdict
from pathlib import Path


def read(path):
    with path.open(newline="",encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def export_global_images(run):
    run=Path(run).resolve()
    final=run/"final_results"
    inventory=read(final/"global_inventory.csv")
    mapping=read(final/"global_id_mapping.csv")
    crops=run/"crops"
    index=read(crops/"crop_index.csv")
    quality_file=crops/"crop_quality.csv"
    quality={}
    if quality_file.is_file():
        quality={(int(r["track_id"]),int(r["frame"])):float(r["quality_score"]) for r in read(quality_file)}
    bytrack=defaultdict(list)
    for r in index:
        tid,fr=int(r["track_id"]),int(r["frame"])
        source=(crops/r["image_path"]).resolve()
        if not source.is_relative_to(crops.resolve()):
            raise ValueError("Unsafe crop path: "+str(source))
        score=quality.get((tid,fr),0.)
        if not math.isfinite(score):
            score=0.
        if source.is_file():
            bytrack[tid].append((score,fr,source))
    members=defaultdict(list)
    for r in mapping:
        members[r["global_id"]].append(int(r["local_track_id"]))
    folder=final/"global_id_images"
    if folder.exists():
        raise FileExistsError(f"Export already exists: {folder}; rename it before regenerating")
    folder.mkdir()
    detail=folder/"members"
    detail.mkdir()
    rows=[]
    cards=[]
    missing=[]
    try:
        for r in sorted(inventory,key=lambda x:x["global_id"]):
            gid=r["global_id"]
            if not re.fullmatch(r"G[0-9]+",gid):
                raise ValueError("Invalid Global ID: "+gid)
            label=r["final_class"] if r["status"].startswith("CONFIRMED") else "uncertain"
            if not re.fullmatch(r"[a-z_]+",label):
                raise ValueError("Invalid label: "+label)
            group=sorted(set(members[gid]))
            choices=[]
            thumbs=[]
            groupdir=detail/gid
            groupdir.mkdir()
            for tid in group:
                if not bytrack[tid]:
                    missing.append(f"{gid}: local {tid}")
                    thumbs.append(f"<p>Local {tid}: crop unavailable</p>")
                    continue
                score,fr,source=max(bytrack[tid],key=lambda x:(x[0],-x[1],str(x[2])))
                name=f"L{tid:05d}_frame_{fr:08d}.jpg"
                shutil.copy2(source,groupdir/name)
                rel=f"members/{gid}/{name}"
                thumbs.append(f'<figure><a href="{rel}"><img src="{rel}"></a><figcaption>Local {tid} | frame {fr}</figcaption></figure>')
                choices.append((score,-fr,-tid,source))
            image=""
            representative_track=""
            representative_frame=""
            if choices:
                _,neg_fr,neg_tid,source=max(choices)
                representative_track=-neg_tid
                representative_frame=-neg_fr
                image=f"{gid}_{label}.jpg"
                shutil.copy2(source,folder/image)
                hero=f'<a href="{image}"><img class="hero" src="{image}"></a>'
            else:
                missing.append(gid)
                hero="<p>No available crop for this Global ID</p>"
            rows.append(dict(global_id=gid,final_class=label,status=r["status"],
                class_confidence=r["class_confidence"],local_track_ids="|".join(map(str,group)),
                representative_local_id=representative_track,representative_frame=representative_frame,
                representative_image=image,available_member_crops=len(choices)))
            esc=html.escape
            cards.append(f'<section><h2>{gid} | {esc(label)}</h2>{hero}'
                f'<p>Class score: {esc(r["class_confidence"])} | {esc(r["status"])}</p>'
                f'<p>Local IDs: {esc(", ".join(map(str,group)))}</p>'
                f'<div class="members">{"".join(thumbs)}</div></section>')
        fields=["global_id","final_class","status","class_confidence","local_track_ids",
            "representative_local_id","representative_frame","representative_image","available_member_crops"]
        with (folder/"global_id_image_index.csv").open("x",newline="",encoding="utf-8") as f:
            w=csv.DictWriter(f,fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        saved=sum(bool(r["representative_image"]) for r in rows)
        (folder/"ALL_GLOBAL_IDS.html").write_text(
            '<!doctype html><html><head><meta charset="utf-8"><title>Global ID evidence</title>'
            '<style>body{font:16px Arial;margin:24px;background:#f4f5f6;color:#222}'
            'main{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:16px}'
            'section{background:white;border:1px solid #ddd;border-radius:8px;padding:16px}'
            'img{max-width:100%;object-fit:contain}.hero{width:250px;height:250px}'
            '.members{display:flex;flex-wrap:wrap;gap:10px}figure{margin:0;width:110px}'
            'figure img{width:110px;height:110px}figcaption{font-size:12px}</style></head><body>'
            f'<h1>All Global IDs ({saved}/{len(rows)} images)</h1>'
            '<p>Representative crops selected by existing crop quality score; not identity ground truth. '
            'Member crops show evidence for checking merges. Labels reflect final inventory.</p>'
            f'<p>Missing evidence: {esc_missing(missing)}</p><main>{"".join(cards)}</main></body></html>',encoding="utf-8")
    except Exception:
        shutil.rmtree(folder)
        raise
    print(f"Global ID evidence: {saved}/{len(rows)} representative images; {len(missing)} missing evidence entries | {folder}",flush=True)
    return folder


def esc_missing(missing):
    return html.escape("; ".join(missing)) if missing else "None"


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",required=True,help="Existing V3 run directory")
    export_global_images(p.parse_args().run)
