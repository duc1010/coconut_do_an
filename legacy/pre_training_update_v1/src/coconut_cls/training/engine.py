"""Classifier training loop; validation macro-F1 selects the best checkpoint."""
import torch
from torch import nn
from src.coconut_core.baseline_config import CLASSES
from src.coconut_core.baseline_runtime import append_row, save_checkpoint
from src.coconut_core.experiment_audit import describe_model, write_json
from src.coconut_cls.models.factory import classifier
from src.coconut_cls.data.datamodule import build_loaders
from src.coconut_cls.evaluation.metrics import report_cls

def classifier_run(model_name, c, out, device):
    size = c['size']
    model = classifier(model_name).to(device)
    describe_model(model, out, {'input_size': size, 'classes': CLASSES})
    loaders = build_loaders(model_name, c, device)
    opt = (torch.optim.RMSprop if model_name == 'mobilenet_v2' else torch.optim.Adam)([p for p in model.parameters() if p.requires_grad], lr=c['lr'][model_name])
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda' and c['amp'])
    best = -1.0
    for ep in range(1, c['epochs'] + 1):
        model.train()
        running = 0.0
        seen = 0
        for x, t in loaders['train']:
            x, t = (x.to(device), t.to(device))
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', enabled=device.type == 'cuda' and c['amp']):
                loss = criterion(model(x), t)
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite classifier loss')
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            running += loss.item() * len(t)
            seen += len(t)
        v = report_cls(model, loaders['val'], device)
        row = {'epoch': ep, 'train_loss': running / seen, 'val_loss': v['loss'], 'val_accuracy': v['accuracy'], 'val_macro_f1': v['macro_f1']}
        print(row, flush=True)
        append_row(out / 'history.csv', row)
        state = {'model_name': model_name, 'model_state': model.state_dict(), 'optimizer': opt.state_dict(), 'scaler': scaler.state_dict(), 'epoch': ep, 'config': c, 'classes': CLASSES}
        if v['macro_f1'] > best:
            best = v['macro_f1']
            save_checkpoint(out / 'best.pth', state)
        save_checkpoint(out / 'last.pth', state)
    model.load_state_dict(torch.load(out / 'best.pth', map_location=device, weights_only=True)['model_state'])
    write_json(out / 'val_metrics.json', report_cls(model, loaders['val'], device))
    if c['evaluate_test']:
        write_json(out / 'test_metrics.json', report_cls(model, loaders['test'], device))


# Compatibility only: old checkpoints and historical callers.
def __getattr__(name):
    if name == 'TrainingEngine':
        from .legacy_engine import TrainingEngine
        return TrainingEngine
    raise AttributeError(name)
