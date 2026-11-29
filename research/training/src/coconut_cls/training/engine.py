import os
"""Classifier training loop; validation macro-F1 selects the best checkpoint."""
import time
import torch
from torch import nn
from src.coconut_core.baseline_config import CLASSES
from src.coconut_core.training_state import EpochState, train_epoch
from src.coconut_core.benchmark import benchmark_batches
from src.coconut_core.reporting import plot_history
from src.coconut_core.experiment_audit import describe_model, write_json
from src.coconut_cls.models.factory import classifier
from src.coconut_cls.data.datamodule import build_loaders
from src.coconut_cls.evaluation.metrics import report_cls

def classifier_run(model_name, c, out, device, resume=False):
    size = c['size']
    model = classifier(model_name,pretrained=not resume).to(device)

    fast = (
        os.environ.get('COCONUT_FAST_RESNET') == '1'
        and device.type == 'cuda'
        and model_name in ('resnet50', 'resnet101')
    )

    if fast:
        torch.backends.cudnn.benchmark = True
        model = model.to(memory_format=torch.channels_last)
        print('RESNET FAST MODE ENABLED', flush=True)
    describe_model(model, out, {'input_size': size, 'classes': CLASSES})
    loaders = build_loaders(model_name, c, device)
    opt = (torch.optim.RMSprop if model_name == 'mobilenet_v2' else torch.optim.Adam)([p for p in model.parameters() if p.requires_grad], lr=c['lr'][model_name])
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler(
        'cuda',
        enabled=device.type == 'cuda' and c['amp'],
        init_scale=128.0
    )
    state=EpochState(model,opt,scaler,c,out,model_name,resume,device)
    def loss_fn(m,batch,d):
        x,t=batch
        if fast:
            x = x.to(d, non_blocking=True, memory_format=torch.channels_last)
            t = t.to(d, non_blocking=True)
        else:
            x,t=x.to(d),t.to(d)
        return criterion(m(x),t),len(t)
    for ep in range(state.start,c['epochs']+1):
        start=time.perf_counter()
        loss=train_epoch(model,loaders['train'],opt,scaler,device,c['amp'],c['accumulate'],loss_fn)
        v=report_cls(model,loaders['val'],device)
        row={'epoch':ep,'train_loss':loss,'val_loss':v['loss'],'val_accuracy':v['accuracy'],'val_macro_f1':v['macro_f1']}
        state.finish(ep,row,v['macro_f1'],time.perf_counter()-start)
        print(row,flush=True)
    model.load_state_dict(torch.load(out / 'best.pth', map_location=device, weights_only=True)['model_state'])
    val=report_cls(model, loaders['val'], device)
    write_json(out / 'val_metrics.json', val)
    from src.coconut_cls.evaluation.plots import plot_confusion
    plot_confusion(val,out/'plots'/'val_confusion.png')
    model.eval()
    write_json(out/'benchmark.json',benchmark_batches(lambda x:model(x), torch.zeros(1,3,size,size,device=device), device))
    write_json(out/'timing.json',{'train_val_epoch_seconds':state.elapsed})
    plot_history(out/'history.csv',out/'plots')
    if c['evaluate_test']:
        write_json(out / 'test_metrics.json', report_cls(model, loaders['test'], device))


# Compatibility only: old checkpoints and historical callers.
def __getattr__(name):
    if name == 'TrainingEngine':
        from .legacy_engine import TrainingEngine
        return TrainingEngine
    raise AttributeError(name)
