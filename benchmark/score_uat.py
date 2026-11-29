"""Summarize actual anonymized UAT responses; blank/missing data never scores."""
import argparse,csv,json
from statistics import mean
p=argparse.ArgumentParser()
p.add_argument("--input",required=True)
a=p.parse_args()
with open(a.input,encoding="utf-8-sig",newline="") as f:rows=list(csv.DictReader(f))
if not rows:p.error("No participant responses")
ids=set();scores=[]
tasks=("task_upload","task_results","task_history","task_feedback","task_ground_truth")
for r in rows:
    i=r["participant_id"].strip()
    if not i or i in ids:p.error("Unique anonymous participant ID required")
    ids.add(i)
    try:s=int(r["csat_1_to_5"])
    except ValueError:p.error("All CSAT ratings must be integers")
    if not 1<=s<=5:p.error("CSAT must be 1–5")
    if any(r[k] not in ("pass","fail","not_run") for k in tasks):p.error("Tasks must be pass/fail/not_run")
    scores.append(s)
print(json.dumps({"participants":len(rows),"mean_csat_1_to_5":mean(scores),
 "csat_satisfied_percent":100*sum(s>=4 for s in scores)/len(scores),
 "tasks":{k:{v:sum(r[k]==v for r in rows) for v in ("pass","fail","not_run")} for k in tasks}},indent=2))
