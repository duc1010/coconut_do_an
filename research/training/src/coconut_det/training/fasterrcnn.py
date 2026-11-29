"""Faster R-CNN training; best validation mAP checkpoint, separate evaluation."""
import time
import torch
from torch.utils.data import DataLoader
from src.coconut_core.baseline_config import SPLITS
from src.coconut_core.training_state import EpochState, train_epoch
from src.coconut_core.benchmark import benchmark_batches
from src.coconut_core.reporting import plot_history
from src.coconut_core.experiment_audit import describe_model, write_json
from src.coconut_det.models.fasterrcnn import detector
from src.coconut_det.data.dataset import DetectionSet, collate
from src.coconut_det.evaluation.metrics import evaluate_det
from src.coconut_det.evaluation.predictions import frcnn_pairs

def frcnn_run(model_name, c, out, device, cache, resume=False):
    m = detector(c['size'], pretrained=not resume, attention=c['fasterrcnn_paper_attention']).to(device)
    describe_model(m, out, {'input_size': c['size'], 'paper_attention': c['fasterrcnn_paper_attention']})
    loaders = {s: DataLoader(DetectionSet(cache, s, augment=s == 'train'), batch_size=c['batch'][model_name] if s == 'train' else 1, shuffle=s == 'train', num_workers=c['workers'], collate_fn=collate) for s in SPLITS if s != 'test' or c['evaluate_test']}
    opt = torch.optim.SGD(m.parameters(), lr=c['lr'][model_name], momentum=0.9, weight_decay=0.0005)
    scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda' and c['amp'])
    state=EpochState(m,opt,scaler,c,out,model_name,resume,device)
    def loss_fn(model,batch,d):
        xs,ts=batch
        xs=[x.to(d) for x in xs];ts=[{k:v.to(d) for k,v in t.items()} for t in ts]
        return sum(model(xs,ts).values()),len(xs)
    for ep in range(state.start,c['epochs']+1):
        start=time.perf_counter()
        loss=train_epoch(m,loaders['train'],opt,scaler,device,c['amp'],c['accumulate'],loss_fn)
        v=evaluate_det(frcnn_pairs(m,loaders['val'],device),c)
        row={'epoch':ep,'train_loss':loss,**v}
        selection_metric = v['map50_95_maxdet100']
        if selection_metric < 0:
            selection_metric = v['map50_maxdet100']
        row['checkpoint_selection_metric'] = selection_metric
        state.finish(ep,row,selection_metric,time.perf_counter()-start)
        print(row,flush=True)
    m.load_state_dict(torch.load(out / 'best.pth', map_location=device, weights_only=True)['model_state'])
    write_json(out / 'val_metrics.json', evaluate_det(frcnn_pairs(m, loaders['val'], device), c))
    m.eval()
    write_json(out/'benchmark.json',benchmark_batches(lambda x:m([x[0]]),torch.zeros(1,3,c['size'],c['size'],device=device),device))
    write_json(out/'timing.json',{'train_val_epoch_seconds':state.elapsed})
    plot_history(out/'history.csv',out/'plots')
    if c['evaluate_test']:
        write_json(out / 'test_metrics.json', evaluate_det(frcnn_pairs(m, loaders['test'], device), c))
