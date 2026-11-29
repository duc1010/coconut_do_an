"""Plot actual numeric history, including vendor YOLO CSVs."""
import csv
from pathlib import Path

def plot_history(path,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    with Path(path).open(encoding='utf-8-sig') as f:
        rows=[{k.strip():v for k,v in row.items()} for row in csv.DictReader(f)]
    if not rows:return
    x=[float(r['epoch']) for r in rows]
    for label,keys in [('loss',[k for k in rows[0] if 'loss' in k.lower()]),('quality',[k for k in rows[0] if any(v in k.lower() for v in ('map','precision','recall','accuracy','f1'))]),('runtime',[k for k in rows[0] if 'seconds' in k.lower()])]:
        if not keys:continue
        fig,ax=plt.subplots(figsize=(8,5))
        for k in keys:
            try:ax.plot(x,[float(r[k]) for r in rows],label=k)
            except (ValueError,TypeError):continue
        ax.set_xlabel('Epoch');ax.set_title(label);ax.legend(fontsize=8);fig.tight_layout();fig.savefig(out/(label+'.png'),dpi=150);plt.close(fig)
