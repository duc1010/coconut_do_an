import argparse,csv,json
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument("--runs",nargs="+",required=True)
p.add_argument("--out",default="outputs/web_benchmark.csv")
a=p.parse_args()
rows=[]
for name in a.runs:
    run=Path(name)
    final=run/"final_results"
    s=json.loads((final/"yield_summary.json").read_text())
    m=json.loads((final/"v3_processing_summary.json").read_text())
    t=m["stage_seconds"]
    resource=run.parent.parent/"web"/"uploads"/run.name/"resource_summary.json"
    r=json.loads(resource.read_text()) if resource.is_file() else {}
    total=t.get("total")
    rows.append(dict(run=run.name,frames=m["decoded_frames"],elapsed_seconds=total,
        end_to_end_fps=m["decoded_frames"]/total if total else "",
        detection_tracking_seconds=t.get("detection_tracking",""),classification_seconds=t.get("classification",""),
        peak_sampled_rss_bytes=r.get("peak_sampled_rss_bytes",""),
        peak_sampled_gpu_device_memory_bytes=r.get("peak_sampled_gpu_device_memory_bytes",""),
        mature=s["mature_coconut_unique"],young=s["young_coconut_unique"],flower=s["coconut_flower_structures_unique"],
        uncertain=s["uncertain_global_ids"],global_ids=s["global_ids_classified"]))
out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
with out.open("w",newline="",encoding="utf-8") as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print(out)
