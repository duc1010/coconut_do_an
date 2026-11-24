"""Summarize only completed experiments; never rank across different tasks."""
import csv,json
from .baseline_config import MODELS,CLASSIFIERS

def summarize(root):
    root.mkdir(parents=True,exist_ok=True)
    for task,names in [('classification',CLASSIFIERS),('detection',MODELS[:3])]:
        rows=[]
        for name in names:
            d=root/name
            if not (d/'completed.json').exists():continue
            for split in ('val','test'):
                f=d/(split+'_metrics.json')
                if not f.exists():continue
                row={'model':name,'split':split}
                row.update({k:v for k,v in json.loads(f.read_text(encoding='utf-8')).items() if isinstance(v,(int,float))})
                # Benchmark scope differs between detection model families; retain scope.
                for file,prefix in [('benchmark.json','bench_'),('timing.json','time_')]:
                    if (d/file).exists():row.update({prefix+k:v for k,v in json.loads((d/file).read_text(encoding='utf-8')).items()})
                rows.append(row)
        if rows:
            keys=list(dict.fromkeys(k for row in rows for k in row))
            with (root/(task+'_comparison.csv')).open('w',newline='',encoding='utf-8') as f:
                w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
        print(task, len(rows),'completed split rows')
