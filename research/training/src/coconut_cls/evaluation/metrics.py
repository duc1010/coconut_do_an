"""Classification metrics from held-out predictions."""
import numpy as np
import torch
from torch import nn
from sklearn.metrics import classification_report, confusion_matrix
from src.coconut_core.baseline_config import CLASSES

def report_cls(model, loader, device):
    model.eval()
    y = []
    pred = []
    loss = 0.0
    criterion = nn.CrossEntropyLoss(reduction='sum')
    with torch.inference_mode():
        for x, t in loader:
            x, t = (x.to(device), t.to(device))
            z = model(x)
            loss += criterion(z, t).item()
            y.extend(t.cpu().tolist())
            pred.extend(z.argmax(1).cpu().tolist())
    r = classification_report(y, pred, labels=list(range(3)), target_names=list(CLASSES), output_dict=True, zero_division=0)
    return {'loss': loss / len(y), 'accuracy': float(np.mean(np.array(y) == pred)), 'macro_f1': r['macro avg']['f1-score'], 'report': r, 'confusion_matrix': confusion_matrix(y, pred, labels=list(range(3))).tolist()}
