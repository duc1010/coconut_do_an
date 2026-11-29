"""B3: Export ALL flagged coconut detection samples for human review.

Place in scripts/detection/step03_error_review.py, then run from project root:
    python -m scripts.detection.step03_error_review

Requires: pip install pillow matplotlib
Reads RAW + B2 CSVs. Writes ONLY reports/data_processing/03_error_review.
Does NOT change, delete or move any RAW images or YOLO labels.
"""

from __future__ import annotations

import argparse
import ast
import csv
import io
import json
import math
import textwrap
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

DIRS = {
    "annotation": ("issues.csv", "annotation_review"),
    "image_quality": ("quality_flags.csv", "image_quality_review"),
    "bbox": ("bbox_outliers.csv", "bbox_review"),
    "duplicate": ("near_duplicate_candidates.csv", "duplicate_review"),
}
COLORS = ["#2dd4bf", "#60a5fa", "#fbbf24", "#fb7185", "#a78bfa", "#9dd476"]
CANVAS_W, CANVAS_H, SIDE_W = 1680, 1020, 420
PALE = "#e7eef6"


def csv_records(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Missing B2 output: {path}. Finish B2 first.")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def class_names(path: Path) -> list[str]:
    data = path.read_text(encoding="utf-8-sig")
    try:
        import yaml
        names = yaml.safe_load(data)["names"]
        if isinstance(names, dict):
            return [str(names[k]) for k in sorted(names, key=lambda k: int(k))]
        if isinstance(names, list):
            return list(map(str, names))
    except (ImportError, AttributeError, TypeError, KeyError, ValueError):
        pass
    for line in data.splitlines():
        if line.strip().startswith("names:"):
            return list(map(str, ast.literal_eval(line.split(":", 1)[1].strip())))
    raise ValueError("Cannot read data.yaml class names")


def font(size: int, bold: bool = False):
    candidates = (["C:/Windows/Fonts/arialbd.ttf", "DejaVuSans-Bold.ttf"] if bold else
                  ["C:/Windows/Fonts/arial.ttf", "DejaVuSans.ttf"])
    for path in candidates:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    return ImageFont.load_default()


def index_by_name(folder: Path, allowed: set[str] | None = None) -> dict[str, Path]:
    output = {}
    for path in folder.rglob("*"):
        if path.is_file() and (allowed is None or path.suffix.lower() in allowed):
            if path.name in output:
                raise ValueError(f"Image filename collision: {path.name}")
            output[path.name] = path
    return output


def short_lines(text: str, limit: int = 47, max_lines: int = 4) -> list[str]:
    wrapped = textwrap.wrap(text, limit, break_long_words=True, break_on_hyphens=False)
    if len(wrapped) > max_lines:
        return wrapped[:max_lines-1] + [wrapped[max_lines-1][:limit-3] + "..."]
    return wrapped


def highlighted_lines(rows: list[dict]) -> set[int]:
    numbers = set()
    for row in rows:
        for token in str(row.get("line", "")).split("|"):
            if token.strip().isdigit():
                numbers.add(int(token.strip()))
    return numbers


def render_annotations(draw: ImageDraw.ImageDraw, bounds: tuple[int, int, int, int],
                       image_size: tuple[int, int], label_path: Path | None,
                       names: list[str], highlight: set[int], category: str):
    if not label_path:
        return
    x0, y0, dw, dh = bounds
    iw, ih = image_size
    if not iw or not ih:
        return
    for lineno, raw in enumerate(label_path.read_text(encoding="utf-8-sig").splitlines(), 1):
        vals = raw.strip().split()
        if len(vals) < 5:
            continue
        try:
            cid = int(vals[0]); coords = [float(v) for v in vals[1:]]
            if not 0 <= cid < len(names):
                continue
            color = "#ff5353" if lineno in highlight else COLORS[cid % len(COLORS)]
            width = 6 if lineno in highlight else 2
            if len(coords) == 4:
                cx, cy, bw, bh = coords
                left = x0 + (cx-bw/2)*dw
                top = y0 + (cy-bh/2)*dh
                right = x0 + (cx+bw/2)*dw
                bottom = y0 + (cy+bh/2)*dh
                # Clamp drawn geometry to image rectangle, not underlying labels.
                left = max(x0, min(x0+dw, left)); right = max(x0, min(x0+dw, right))
                top = max(y0, min(y0+dh, top)); bottom = max(y0, min(y0+dh, bottom))
                if right > left and bottom > top:
                    draw.rectangle((left, top, right, bottom), outline=color, width=width)
                else:
                    draw.line((left-9, top-9, left+9, top+9), fill=color, width=5)
                    draw.line((left+9, top-9, left-9, top+9), fill=color, width=5)
                if category in {"annotation", "bbox"}:
                    draw.text((left+3, max(y0, top-23)), f"L{lineno} {names[cid]}",
                              font=font(17, True), fill=color, stroke_width=2, stroke_fill="black")
            elif len(coords) >= 6 and len(coords) % 2 == 0:
                pts = [(x0 + coords[j]*dw, y0 + coords[j+1]*dh)
                       for j in range(0,len(coords),2)]
                draw.line(pts+[pts[0]], fill=color, width=6 if lineno in highlight else 3)
                if category == "annotation":
                    draw.text(pts[0], f"L{lineno} POLYGON", font=font(17, True),
                              fill=color, stroke_width=2, stroke_fill="black")
        except (ValueError, OverflowError):
            continue


def open_preview(path: Path, width: int, height: int) -> tuple[Image.Image, tuple[int, int]]:
    with Image.open(path) as source:
        source = ImageOps.exif_transpose(source)
        original_size = source.size
        img = source.convert("RGB")
        img.thumbnail((width, height), Image.Resampling.LANCZOS)
        return img, original_size


def render_single(source: Path, label: Path | None, names: list[str],
                  category: str, records: list[dict], destination: Path):
    canvas = Image.new("RGB", (CANVAS_W, CANVAS_H), "#101b2b")
    draw = ImageDraw.Draw(canvas)
    draw.text((30, 21), f"B3 | {category.replace('_',' ').upper()}",
              fill="#8cefd3", font=font(30, True))
    draw.text((30, 69), source.name[:115], fill="#f5f7fc", font=font(20))
    picture, original_size = open_preview(source, 1200, 875)
    bx, by = 30 + (1200-picture.width)//2, 112 + (875-picture.height)//2
    canvas.paste(picture, (bx, by))
    draw.rectangle((bx,by,bx+picture.width,by+picture.height), outline="#c5d2dd", width=2)
    render_annotations(draw, (bx, by, picture.width, picture.height), original_size,
                       label, names, highlighted_lines(records), category)

    sx = CANVAS_W - SIDE_W + 20
    draw.rectangle((sx-15,0,CANVAS_W,CANVAS_H), fill="#1a2a40")
    draw.text((sx,40), "REVIEW CASE DETAILS", fill="#e7eef6", font=font(23,True))
    draw.text((sx,91), f"Image: {original_size[0]}x{original_size[1]}",
              fill="#9ed7e6", font=font(19))
    draw.text((sx,132), f"Flags / findings: {len(records)}", fill="#9ed7e6", font=font(19))
    cursor = 186
    for idx, row in enumerate(records):
        heading = f"#{idx+1}: {row.get('issue') or row.get('flag') or 'CHECK'}"
        for line in short_lines(heading, 33, 2):
            draw.text((sx,cursor), line, fill="#ffcf84", font=font(19,True)); cursor+=27
        if row.get("line"):
            draw.text((sx,cursor), f"Label line: {row['line']}", fill="white", font=font(17)); cursor+=25
        for line in short_lines(str(row.get("details","")), 41, 2):
            draw.text((sx,cursor), line, fill="#bac8d8", font=font(15)); cursor+=22
        cursor+=21
        if cursor > 850:
            draw.text((sx,900), "Other details in review_decisions.csv", fill="#ffcf84", font=font(16))
            break
    draw.text((sx,960), "NO AUTOMATIC DELETION", fill="#77edba", font=font(18,True))
    destination.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(destination, optimize=True)


def render_pair(a: Path, b: Path, labels: dict[str, Path], names: list[str],
                record: dict, destination: Path):
    canvas = Image.new("RGB", (1700, 1060), "#101b2b")
    draw = ImageDraw.Draw(canvas)
    draw.text((28, 18), f"B3 | NEAR-DUPLICATE CANDIDATE | pHash distance: {record.get('distance','?')}",
              fill="#8cefd3", font=font(28,True))
    for col, path in enumerate((a,b)):
        x = 28 + col*845
        draw.text((x,70), f"{'A' if col==0 else 'B'}: {path.name[:59]}",
                  fill="white", font=font(20))
        picture, original_size = open_preview(path, 805, 900)
        bx,by=x+(805-picture.width)//2,122+(900-picture.height)//2
        canvas.paste(picture, (bx,by))
        draw.rectangle((bx,by,bx+picture.width,by+picture.height),outline="#b9ccd8",width=2)
        render_annotations(draw, (bx,by,picture.width,picture.height), original_size,
                           labels.get(path.stem), names, set(), "duplicate")
    draw.text((34,1026), "Same scene does not always mean redundant. Compare viewing angle, labels and sharpness.",
              fill="#a5baca", font=font(19))
    destination.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(destination, optimize=True)


def page_contact_sheets(image_paths: list[Path], folder: Path, name: str, page_size=12):
    if not image_paths:
        return []
    results = []
    cols = 3
    tile_w, tile_h = 490, 320
    for start in range(0,len(image_paths),page_size):
        chosen=image_paths[start:start+page_size]
        rows=math.ceil(len(chosen)/cols)
        sheet=Image.new("RGB",(cols*tile_w,rows*tile_h), "#e9eff5")
        draw=ImageDraw.Draw(sheet)
        for i,p in enumerate(chosen):
            with Image.open(p) as image:
                image=image.convert("RGB"); image.thumbnail((tile_w-18,tile_h-50))
                x=(i%cols)*tile_w+9; y=(i//cols)*tile_h+32
                sheet.paste(image, (x,y))
                draw.text((x,y-25),p.stem[:53],fill="#15283a",font=font(17,True))
        dest=folder/f"{name}_page_{start//page_size+1:03d}.png"
        sheet.save(dest, optimize=True)
        results.append(dest)
    return results


def save_csv(path: Path, fieldnames: list[str], rows: list[dict]):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer=csv.DictWriter(stream,fieldnames=fieldnames,extrasaction="ignore")
        writer.writeheader();writer.writerows(rows)


def summary_png(counts: dict[str,int], output: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(12,6),layout="constrained")
    keys=["annotation","image_quality","bbox","duplicate"]
    values=[counts[k] for k in keys]
    bars=ax.bar(["Annotation cases","Quality cases","BBox cases","Near-dup pairs"],
                values,color=["#df6664","#edaa61","#9e88c6","#51a79d"])
    ax.bar_label(bars,padding=4)
    ax.set_title("COCONUT DETECTION — B3 REVIEW CASES",fontsize=16,weight="bold")
    ax.set_ylabel("Review decisions required (cases, not unique images)")
    ax.grid(axis="y",alpha=.2);ax.set_axisbelow(True)
    fig.savefig(output/"review_overview.png",dpi=180,bbox_inches="tight")
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description="B3: Export review PNG for EVERY B2 flagged case")
    parser.add_argument("--raw",default="data/detection/raw")
    parser.add_argument("--b2",default="reports/data_processing/02_quality_assessment")
    parser.add_argument("--output",default="reports/data_processing/03_error_review")
    args=parser.parse_args()
    raw,b2,output=Path(args.raw).resolve(),Path(args.b2).resolve(),Path(args.output).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"B3 output not empty: {output}. Use a NEW --output directory.")
    if not (raw/"images").is_dir() or not (raw/"labels").is_dir():
        raise FileNotFoundError("RAW images / labels missing")
    names=class_names(raw/"data.yaml")
    images=index_by_name(raw/"images",{".jpg",".jpeg",".png",".bmp",".webp",".tif",".tiff"})
    labels={p.stem:p for p in (raw/"labels").rglob("*.txt")}

    data={key:csv_records(b2/csv_name) for key,(csv_name,_) in DIRS.items()}
    required=set()
    for category in ("annotation","image_quality","bbox"):
        required.update(r["image"] for r in data[category] if Path(r["image"]).suffix.lower() in
                        {".jpg",".jpeg",".png",".bmp",".webp",".tif",".tiff"})
    for row in data["duplicate"]:
        required.update([row["image_a"],row["image_b"]])
    missing=sorted(required - images.keys())
    if missing:
        raise FileNotFoundError(f"B2 refers to missing images; no changes made. First examples: {missing[:5]}")
    output.mkdir(parents=True,exist_ok=False) if not output.exists() else None

    decisions=[]; index=[]; totals=Counter()
    for category,(csv_name,subdir) in DIRS.items():
        folder=output/subdir;folder.mkdir(exist_ok=True)
        group=defaultdict(list)
        for i,row in enumerate(data[category],1):
            if category!="duplicate" and row["image"] not in images:
                # Orphan label / missing image: documented as text, no PNG possible.
                display=""
            else:
                display=""
            if category=="duplicate":
                dest=folder/f"pair_{i:03d}.png"
                render_pair(images[row["image_a"]],images[row["image_b"]],labels,names,row,dest)
                display=str(dest.relative_to(output)).replace("\\","/")
                index.append({"category":category,"png":display,"original":row["image_a"],
                              "second_image":row["image_b"],"case_count":1})
            else:
                group[row["image"]].append((i,row))
            totals[category]+=1
            decisions.append({"case_id":f"{category[:2].upper()}-{i:04d}",
                              "category":category,
                              "image_a":row.get("image",row.get("image_a","")),
                              "image_b":row.get("image_b",""),
                              "label_line":row.get("line",""),
                              "flag":row.get("issue",row.get("flag","near_duplicate_candidate")),
                              "details":row.get("details",f"pHash distance={row.get('distance','')}"),
                              "review_png":display,
                              "decision":"PENDING", "notes":""})
        if category!="duplicate":
            for j,(image_name,case_rows) in enumerate(sorted(group.items()),1):
                if image_name not in images:
                    continue
                dest=folder/f"review_{j:03d}.png"
                render_single(images[image_name],labels.get(images[image_name].stem),names,
                              category,[r for _,r in case_rows],dest)
                png=str(dest.relative_to(output)).replace("\\","/")
                index.append({"category":category,"png":png,"original":image_name,
                              "second_image":"","case_count":len(case_rows)})
                for case_i,_ in case_rows:
                    decisions[[i for i,row in enumerate(decisions) if row["case_id"]==f"{category[:2].upper()}-{case_i:04d}"][0]]["review_png"]=png
        files=sorted(folder.glob("*.png"))
        page_contact_sheets(files,output,f"contact_sheet_{category}")

    save_csv(output/"review_decisions.csv",
             ["case_id","category","image_a","image_b","label_line","flag","details","review_png","decision","notes"],decisions)
    save_csv(output/"review_index.csv",
             ["category","png","original","second_image","case_count"],index)
    save_csv(output/"review_summary.csv",["category","cases","png_files"],
             [{"category":c,"cases":totals[c],"png_files":sum(r["category"]==c for r in index)}
              for c in DIRS])
    summary_png(totals,output)
    (output/"HOW_TO_REVIEW.txt").write_text(
        "B3 RAW QUALITY REVIEW - DO NOT EDIT RAW\n\n"
        "1) Open contact_sheet_*.png for an overview.\n"
        "2) Open corresponding folders for full-resolution annotated previews.\n"
        "3) Update review_decisions.csv decision from PENDING to one of:\n"
        "   KEEP, FIX_BBOX, REMOVE_BBOX, REMOVE_IMAGE, KEEP_A, KEEP_B, KEEP_BOTH.\n"
        "4) For duplicate pairs: keep both if they genuinely provide different views.\n"
        "5) A large flower bbox due to close-up is not automatically wrong.\n"
        "6) Do not execute B4 until the decisions are reviewed.\n",
        encoding="utf-8")

    archive=output/"b3_review_bundle.zip"
    with zipfile.ZipFile(archive,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for file in output.rglob("*"):
            if file.is_file() and file!=archive:
                z.write(file,file.relative_to(output))
    print("\n=== B3: FULL VISUAL REVIEW EXPORTED (READ-ONLY) ===")
    for category in DIRS:
        print(f"{category}: {totals[category]} cases | {sum(r['category']==category for r in index)} PNG previews")
    print(f"TOTAL REVIEW DECISIONS: {len(decisions)}")
    print(f"Saved case PNGs + contact sheets + CSV + ZIP to: {output}")
    print(f"UPLOAD THIS FILE FOR JOINT REVIEW: {archive}")
    print("No RAW images or labels were changed.")


if __name__=="__main__":
    main()
