"""B5+B6: Group-safe Train/Val/Test split + validated CSV/PNG statistics.

Copy to scripts/detection/step05_split_and_step06_audit.py, then run:
    python -m scripts.detection.step05_split_and_step06_audit

Reads data/detection/processed/data_clean and the B4 duplicate report.
Creates NEW split output; never alters RAW or B4's data_clean folder.
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import math
import random
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
SPLITS = ("train", "val", "test")


def read_csv(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def index_files(folder: Path, suffixes: set[str]) -> dict[str, Path]:
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    found = {}
    for file in folder.rglob("*"):
        if not file.is_file() or file.suffix.lower() not in suffixes:
            continue
        if file.stem in found:
            raise ValueError(f"Ambiguous file stem in {folder}: {file.stem}")
        found[file.stem] = file
    return found


def class_names(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8-sig")
    try:
        import yaml
        names = yaml.safe_load(text)["names"]
    except (ImportError, ValueError, TypeError, KeyError, AttributeError):
        names = None
    if isinstance(names, dict):
        return [str(names[k]) for k in sorted(names, key=int)]
    if isinstance(names, list):
        return list(map(str, names))
    for line in text.splitlines():
        if line.lstrip().startswith("names:"):
            value = ast.literal_eval(line.split(":", 1)[1].strip())
            if isinstance(value, list):
                return [str(v) for v in value]
    raise ValueError(f"Unable to parse class mapping from {path}")


def parse_labels(path: Path, nc: int) -> list[tuple[int, float, float, float, float]]:
    result = []
    for number, raw in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not raw.strip():
            continue
        vals = raw.split()
        if len(vals) != 5:
            raise ValueError(f"Expected 5 YOLO fields: {path} line {number}")
        try:
            cid = int(vals[0])
            x, y, w, h = map(float, vals[1:])
        except ValueError as exc:
            raise ValueError(f"Malformed YOLO data: {path} line {number}") from exc
        if not 0 <= cid < nc or not all(map(math.isfinite, (x, y, w, h))):
            raise ValueError(f"Unknown class/nonfinite bbox: {path} line {number}")
        if w <= 0 or h <= 0 or x-w/2 < -1e-7 or y-h/2 < -1e-7 or x+w/2 > 1+1e-7 or y+h/2 > 1+1e-7:
            raise ValueError(f"Invalid bbox geometry: {path} line {number}: {raw}")
        result.append((cid, x, y, w, h))
    return result


class UnionFind:
    def __init__(self, items: set[str]):
        self.parent = {s:s for s in items}

    def find(self, item: str) -> str:
        p = self.parent[item]
        if p != item:
            self.parent[item] = self.find(p)
        return self.parent[item]

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra,rb)] = min(ra,rb)


@dataclass
class Group:
    id: str
    members: list[str]
    box_count: np.ndarray
    class_images: np.ndarray

    @property
    def size(self) -> int:
        return len(self.members)


def group_images(stems: set[str], images: dict[str, Path], annotations: dict[str, list], b4_rows: list[dict], nc: int) -> tuple[list[Group], int]:
    uf = UnionFind(stems)
    duplicate_group = defaultdict(list)
    for row in b4_rows:
        stem = Path(row["image"]).stem
        if stem in stems:
            duplicate_group[row["group_id"]].append(stem)
    for members in duplicate_group.values():
        for member in members[1:]:
            uf.union(members[0], member)
    # Any Roboflow export variants from the same original filename also stay together.
    original_ids = defaultdict(list)
    for stem in stems:
        before_hash = stem.split("_jpg.rf.", 1)[0]
        original_ids[before_hash].append(stem)
    for members in original_ids.values():
        for member in members[1:]:
            uf.union(members[0], member)
    groups = defaultdict(list)
    for stem in stems:
        groups[uf.find(stem)].append(stem)
    result = []
    for idx, members in enumerate(sorted((sorted(v) for v in groups.values()), key=lambda m:m[0]), 1):
        box_count = np.zeros(nc, dtype=np.int64)
        class_images = np.zeros(nc, dtype=np.int64)
        for stem in members:
            classes = Counter(b[0] for b in annotations[stem])
            for cid, number in classes.items():
                box_count[cid] += number
                class_images[cid] += 1
        result.append(Group(f"G{idx:04d}", members, box_count, class_images))
    grouped_image_count = sum(len(g.members) for g in result if g.size > 1)
    return result, grouped_image_count


def allocate_groups(groups: list[Group], fractions: tuple[float,float,float], seed: int, nc: int) -> dict[str,str]:
    rng = random.Random(seed)
    total_images = sum(g.size for g in groups)
    total_box = sum((g.box_count for g in groups), np.zeros(nc, dtype=np.int64))
    total_class_images = sum((g.class_images for g in groups), np.zeros(nc, dtype=np.int64))
    # Rarer labels get more weight; in particular hoa_dua must be represented in all splits.
    rarity = np.sqrt((total_box.sum()+1)/(total_box+1))
    rarity = np.minimum(rarity, 8.0)

    targets = {
        split: (total_images * fractions[i], total_box*fractions[i], total_class_images*fractions[i])
        for i,split in enumerate(SPLITS)
    }
    counts = {s: np.zeros(1+nc*2, dtype=np.float64) for s in SPLITS}
    target_vecs = {
        s: np.concatenate(([a], b, c)).astype(float)
        for s, (a,b,c) in targets.items()
    }
    weights = np.concatenate(([3.0], 0.5*rarity, 1.8*rarity))
    contributions = {g.id:np.concatenate(([g.size], g.box_count, g.class_images)).astype(float) for g in groups}

    # Order by presence of rare classes, not by original filename order.
    shuffled = list(groups)
    rng.shuffle(shuffled)
    shuffled.sort(key=lambda g:(-float((g.class_images*rarity).sum()), -g.size))
    assignments = {}
    for g in shuffled:
        contribution = contributions[g.id]
        options = []
        for i,split in enumerate(SPLITS):
            target = target_vecs[split]
            previous = counts[split]
            updated = previous + contribution
            # Incremental normalized squared-error; group assignment is atomic.
            delta = float(np.sum(weights*((updated-target)**2-(previous-target)**2)/np.maximum(target,1)))
            # Do not materially overflow the desired image budget.
            overflow = max(0, updated[0]-target[0]-max(2,g.size))
            delta += 80*overflow*overflow
            options.append((delta, i, split))
        chosen = min(options)[2]
        assignments[g.id] = chosen
        counts[chosen] += contribution

    def loss() -> float:
        return sum(float(np.sum(weights*(counts[s]-target_vecs[s])**2/np.maximum(target_vecs[s],1))) for s in SPLITS)

    # Small deterministic local refinement to improve class distribution.
    shuffled2 = list(groups)
    for _ in range(3):
        rng.shuffle(shuffled2)
        improved = False
        for g in shuffled2:
            here = assignments[g.id]
            contribution = contributions[g.id]
            if counts[here][0] <= contribution[0]:
                continue
            original = loss()
            winner, best_loss = here, original
            for to in SPLITS:
                if to == here:
                    continue
                counts[here] -= contribution
                counts[to] += contribution
                score = loss()
                counts[to] -= contribution
                counts[here] += contribution
                if score < best_loss - 1e-8:
                    winner, best_loss = to, score
            if winner != here:
                counts[here] -= contribution
                counts[winner] += contribution
                assignments[g.id] = winner
                improved = True
        if not improved:
            break

    for cid in range(nc):
        if total_class_images[cid] >= 3 and any(counts[s][1+nc+cid] == 0 for s in SPLITS):
            raise RuntimeError(f"Class {cid} missing from a split. Adjust split ratios/seed, do not accept this split.")
    return assignments


def summarize(path: Path, classes: list[str]) -> tuple[dict[str,dict], list[dict]]:
    nc = len(classes)
    summary = {}
    table = []
    for split in SPLITS:
        imgs = index_files(path / split / "images", IMAGE_EXTS)
        labels = index_files(path / split / "labels", {".txt"})
        if set(imgs) != set(labels):
            raise ValueError(f"Image/label mismatch in {split}")
        box_counts = Counter()
        image_counts = Counter()
        for stem, lbl in labels.items():
            parsed = parse_labels(lbl, nc)
            for cid,x,y,w,h in parsed:
                box_counts[cid] += 1
            for cid in {x[0] for x in parsed}:
                image_counts[cid] += 1
        summary[split] = {"images":len(imgs), "labels":len(labels), "boxes":sum(box_counts.values()),
                          "box_counts":dict(box_counts), "image_class_counts":dict(image_counts)}
        for cid,name in enumerate(classes):
            table.append({"split":split,"class_id":cid,"class_name":name,"boxes":box_counts[cid],
                          "images_containing_class":image_counts[cid]})
    return summary, table


def save_figures(folder: Path, summary: dict, table: list[dict], classes: list[str], assignment: dict[str,str], groups: list[Group], images: dict[str,Path], annotations: dict[str,list]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    folder.mkdir(parents=True, exist_ok=True)
    fig,ax = plt.subplots(1,2,figsize=(12,4.8),constrained_layout=True)
    ax[0].bar(SPLITS,[summary[s]["images"] for s in SPLITS],color=["#2e8079","#e2a148","#737fba"])
    for i,s in enumerate(SPLITS):
        ax[0].text(i,summary[s]["images"]+4,str(summary[s]["images"]),ha="center")
    ax[0].set_ylim(0,max(summary[s]["images"] for s in SPLITS)*1.14)
    ax[0].set_title("Images per split")
    xx = np.arange(len(classes))
    for i,split in enumerate(SPLITS):
        ax[1].bar(xx+(i-1)*.24,[next(r["boxes"] for r in table if r["split"]==split and r["class_id"]==cid) for cid in range(len(classes))],.24,label=split)
    ax[1].set_xticks(xx,classes,rotation=15)
    ax[1].set_title("YOLO bbox distribution by class")
    ax[1].legend()
    fig.savefig(folder/"split_and_bbox_distribution.png",dpi=160,facecolor="white")
    plt.close(fig)

    fig,ax=plt.subplots(figsize=(9,4.6),constrained_layout=True)
    for i,split in enumerate(SPLITS):
        totals=np.array([next(r["images_containing_class"] for r in table if r["split"]==split and r["class_id"]==cid) for cid in range(len(classes))])
        ax.bar(xx+(i-1)*.24,totals,.24,label=split)
    ax.set_xticks(xx,classes,rotation=15)
    ax.set_title("Number of images containing each class (can overlap)")
    ax.legend()
    fig.savefig(folder/"class_images_by_split.png",dpi=160,facecolor="white")
    plt.close(fig)

    # Real annotated examples from each split, not AI-generated illustrations.
    canvas=Image.new("RGB",(1050,3*360),"white")
    draw=ImageDraw.Draw(canvas)
    chosen={s:[] for s in SPLITS}
    for g in sorted(groups,key=lambda x:x.id):
        split=assignment[g.id]
        for stem in g.members:
            if len(chosen[split])<2:
                chosen[split].append(stem)
    for row,split in enumerate(SPLITS):
        draw.text((10,row*360+8),split.upper(),fill="#12202c")
        for col,stem in enumerate(chosen[split]):
            with Image.open(images[stem]) as im:
                preview=ImageOps.exif_transpose(im).convert("RGB")
                preview.thumbnail((490,310),Image.Resampling.LANCZOS)
            x0=20+col*520+(490-preview.width)//2
            y0=row*360+35+(310-preview.height)//2
            canvas.paste(preview,(x0,y0))
            for cid,cx,cy,bw,bh in annotations[stem]:
                color=(20,185,160) if cid==0 else (255,175,38) if cid==1 else (150,80,230)
                a=x0+(cx-bw/2)*preview.width; b=y0+(cy-bh/2)*preview.height
                c=x0+(cx+bw/2)*preview.width; d=y0+(cy+bh/2)*preview.height
                draw.rectangle((a,b,c,d),outline=color,width=2)
            draw.text((15+col*520,row*360+344),stem[:34],fill="#12202c")
    canvas.save(folder/"annotated_split_examples.png")


def discover_b4(folder: Path) -> Path:
    candidates = []
    for candidate in folder.glob("04_cleaning_20*"):
        summary=candidate/"summary.json"
        if summary.is_file():
            try:
                data=json.loads(summary.read_text(encoding="utf-8"))
                if data.get("mode")=="APPLY":
                    candidates.append(candidate)
            except (ValueError, OSError):
                pass
    if not candidates:
        raise FileNotFoundError("No successful B4 APPLY report found. Specify --b4-report explicitly.")
    return sorted(candidates)[-1]


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean",type=Path,default=Path("data/detection/processed/data_clean"))
    parser.add_argument("--output",type=Path,default=Path("data/detection/processed/dataset_split"))
    parser.add_argument("--report-root",type=Path,default=Path("reports/data_processing"))
    parser.add_argument("--b4-report",type=Path,default=None)
    parser.add_argument("--train",type=float,default=0.70)
    parser.add_argument("--val",type=float,default=0.15)
    parser.add_argument("--test",type=float,default=0.15)
    parser.add_argument("--seed",type=int,default=42)
    args=parser.parse_args()
    fractions=(args.train,args.val,args.test)
    if not all(0<x<1 for x in fractions) or abs(sum(fractions)-1)>1e-9:
        parser.error("Train + val + test must equal 1 and all must be positive")
    if args.output.exists():
        raise FileExistsError(f"Output already exists: {args.output}. Choose a NEW --output; never overwrite a split.")

    b4=args.b4_report or discover_b4(args.report_root)
    duplicate_decisions=read_csv(b4/"duplicate_decisions.csv")
    images=index_files(args.clean/"images",IMAGE_EXTS)
    labels=index_files(args.clean/"labels",{".txt"})
    if not images or set(images)!=set(labels):
        raise ValueError(f"Clean image-label mismatch. Images={len(images)} labels={len(labels)}")
    names=class_names(args.clean/"data.yaml")
    annotations={stem:parse_labels(file,len(names)) for stem,file in labels.items()}
    groups, related_images=group_images(set(images),images,annotations,duplicate_decisions,len(names))
    allocations=allocate_groups(groups,fractions,args.seed,len(names))
    by_stem={stem:allocations[g.id] for g in groups for stem in g.members}

    stamp=datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    stage=args.output.parent/f"{args.output.name}.STAGING_{stamp}"
    if stage.exists():
        raise FileExistsError(stage)
    for split in SPLITS:
        (stage/split/"images").mkdir(parents=True,exist_ok=False)
        (stage/split/"labels").mkdir(parents=True,exist_ok=False)
    for stem,split in sorted(by_stem.items()):
        shutil.copy2(images[stem],stage/split/"images"/images[stem].name)
        shutil.copy2(labels[stem],stage/split/"labels"/labels[stem].name)

    yaml_file=stage/"data.yaml"
    future_path=args.output.resolve().as_posix()
    yaml_file.write_text(
        f"path: '{future_path}'\ntrain: train/images\nval: val/images\ntest: test/images\n"
        f"nc: {len(names)}\nnames: [{', '.join(repr(n) for n in names)}]\n",
        encoding="utf-8"
    )

    audited, class_table=summarize(stage,names)
    before_total=Counter(b[0] for rows in annotations.values() for b in rows)
    copied_total=Counter()
    for row in class_table:
        copied_total[row["class_id"]]+=row["boxes"]
    if sum(audited[s]["images"] for s in SPLITS)!=len(images) or before_total!=copied_total:
        raise RuntimeError(f"B6 counts mismatch; STAGING preserved at {stage}")
    # Verify every image stays with its group and no stem leaks across splits.
    sets={s:set(index_files(stage/s/"images",IMAGE_EXTS)) for s in SPLITS}
    if any(sets[a]&sets[b] for a in SPLITS for b in SPLITS if a<b):
        raise RuntimeError("Image leak across splits")
    if any(len({by_stem[m] for m in g.members})!=1 for g in groups):
        raise RuntimeError("Related-image group split across Train/Val/Test")

    report=args.report_root/f"05_split_and_06_statistics_{stamp}"
    report.mkdir(parents=True,exist_ok=False)
    rows=[]
    for split in SPLITS:
        data=audited[split]
        rows.append({"split":split,"images":data["images"],"labels":data["labels"],
                     "boxes":data["boxes"],"image_ratio":f"{data['images']/len(images):.6f}",
                     "related_groups":sum(allocations[g.id]==split for g in groups)})
    rows.append({"split":"TOTAL","images":len(images),"labels":len(labels),
                 "boxes":sum(before_total.values()),"image_ratio":"1.000000","related_groups":len(groups)})
    write_csv(report/"split_summary.csv",["split","images","labels","boxes","image_ratio","related_groups"],rows)
    for r in class_table:
        r["share_of_class_boxes"]=(f"{r['boxes']/before_total[r['class_id']]:.6f}" if before_total[r["class_id"]] else "0")
        r["share_within_split"]=(f"{r['boxes']/audited[r['split']]['boxes']:.6f}" if audited[r["split"]]["boxes"] else "0")
    write_csv(report/"class_distribution.csv",
              ["split","class_id","class_name","boxes","images_containing_class","share_of_class_boxes","share_within_split"],class_table)
    group_rows=[]
    for g in groups:
        group_rows.append({"group_id":g.id,"split":allocations[g.id],"image_count":g.size,
                           "images":"|".join(images[m].name for m in g.members),
                           "boxes_by_class":json.dumps({names[i]:int(v) for i,v in enumerate(g.box_count)},ensure_ascii=False)})
    write_csv(report/"group_assignments.csv",["group_id","split","image_count","images","boxes_by_class"],group_rows)
    img_rows=[]
    for g in groups:
        for stem in g.members:
            hist=Counter(b[0] for b in annotations[stem])
            image_hash=sha256(images[stem])
            label_hash=sha256(labels[stem])
            split=allocations[g.id]
            if sha256(stage/split/"images"/images[stem].name)!=image_hash or sha256(stage/split/"labels"/labels[stem].name)!=label_hash:
                raise RuntimeError(f"File checksum changed during B5 copy: {stem}. STAGING preserved at {stage}")
            img_rows.append({"image":images[stem].name,"label":labels[stem].name,
                             "split":split,"group_id":g.id,"bbox_total":len(annotations[stem]),
                             "boxes_by_class":json.dumps({names[k]:v for k,v in hist.items()},ensure_ascii=False),
                             "image_sha256":image_hash,"label_sha256":label_hash})
    write_csv(report/"image_assignments.csv",["image","label","split","group_id","bbox_total","boxes_by_class","image_sha256","label_sha256"],img_rows)
    save_figures(report/"figures",audited,class_table,names,allocations,groups,images,annotations)
    status={"status":"PASS","source_clean":str(args.clean),"b4_report":str(b4),
            "output":str(args.output),"report":str(report),"seed":args.seed,"fractions":dict(zip(SPLITS,fractions)),
            "images_before_and_after":len(images),"boxes_before_and_after":sum(before_total.values()),
            "related_groups":len(groups),"images_in_multi_image_groups":related_images,
            "known_related_images_split_across_sets":0,"class_names":names,"audited":audited,
            "limitations":"Known near-duplicates and same-source filename variants are grouped. Unknown same-tree images cannot be identified from YOLO labels alone."}
    (report/"validation.json").write_text(json.dumps(status,ensure_ascii=False,indent=2),encoding="utf-8")
    if args.output.exists():
        raise FileExistsError(args.output)
    stage.rename(args.output)
    print("\n=== B5 SPLIT + B6 AUDIT: PASSED ===")
    for split in SPLITS:
        item=audited[split]
        print(f"{split.upper():5s}: images={item['images']:4d} | labels={item['labels']:4d} | boxes={item['boxes']:5d}")
        print("       "+" | ".join(f"{names[i]}={item['box_counts'].get(i,0)}" for i in range(len(names))))
    print(f"TOTAL: images={len(images)}, valid_bboxes={sum(before_total.values())}; group leakage=0")
    print(f"DATASET: {args.output.resolve()}")
    print(f"CSV + PNG + JSON: {report.resolve()}")
    print("RAW and B4 data_clean: UNCHANGED")


if __name__=="__main__":
    main()
