"""Confusion matrix from actual validation metrics."""
from src.coconut_core.baseline_config import CLASSES

def plot_confusion(metrics,path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    path.parent.mkdir(parents=True,exist_ok=True)
    cm=metrics['confusion_matrix'];fig,ax=plt.subplots(figsize=(7,6));im=ax.imshow(cm,cmap='Blues')
    for i in range(3):
        for j in range(3):ax.text(j,i,str(cm[i][j]),ha='center',va='center',color='white' if cm[i][j]>max(map(max,cm))/2 else 'black')
    ax.set_xticks(range(3),CLASSES,rotation=25,ha='right');ax.set_yticks(range(3),CLASSES);ax.set_xlabel('Predicted');ax.set_ylabel('True');fig.colorbar(im,ax=ax);fig.tight_layout();fig.savefig(path,dpi=150);plt.close(fig)
