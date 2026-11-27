"""Faster R-CNN training; best validation mAP checkpoint, separate evaluation."""
import torch
from torch.utils.data import DataLoader
from src.coconut_core.baseline_config import SPLITS
from src.coconut_core.baseline_runtime import append_row, save_checkpoint
from src.coconut_core.experiment_audit import describe_model, write_json
from src.coconut_det.models.fasterrcnn import detector
from src.coconut_det.data.dataset import DetectionSet, collate
from src.coconut_det.evaluation.metrics import evaluate_det
from src.coconut_det.evaluation.predictions import frcnn_pairs

def frcnn_run(model_name, c, out, device, cache):
    m = detector(c['size'], attention=c['fasterrcnn_paper_attention']).to(device)
    describe_model(m, out, {'input_size': c['size'], 'paper_attention': c['fasterrcnn_paper_attention']})
    loaders = {s: DataLoader(DetectionSet(cache, s, augment=s == 'train'), batch_size=c['batch'][model_name] if s == 'train' else 1, shuffle=s == 'train', num_workers=c['workers'], collate_fn=collate) for s in SPLITS if s != 'test' or c['evaluate_test']}
    opt = torch.optim.SGD(m.parameters(), lr=c['lr'][model_name], momentum=0.9, weight_decay=0.0005)
    scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda' and c['amp'])
    best = -1.0
    for ep in range(1, c['epochs'] + 1):
        m.train()
        total = 0.0
        for xs, ts in loaders['train']:
            xs = [x.to(device) for x in xs]
            ts = [{k: v.to(device) for k, v in t.items()} for t in ts]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', enabled=device.type == 'cuda' and c['amp']):
                loss = sum(m(xs, ts).values())
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite detector loss')
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += loss.item() * len(xs)
        v = evaluate_det(frcnn_pairs(m, loaders['val'], device), c)
        row = {'epoch': ep, 'train_loss': total / len(loaders['train'].dataset), **v}
        append_row(out / 'history.csv', row)
        print(row, flush=True)
        state = {'model_name': model_name, 'model_state': m.state_dict(), 'optimizer': opt.state_dict(), 'scaler': scaler.state_dict(), 'epoch': ep, 'config': c}
        if v['map50_95_maxdet300'] > best:
            best = v['map50_95_maxdet300']
            save_checkpoint(out / 'best.pth', state)
        save_checkpoint(out / 'last.pth', state)
    m.load_state_dict(torch.load(out / 'best.pth', map_location=device, weights_only=True)['model_state'])
    write_json(out / 'val_metrics.json', evaluate_det(frcnn_pairs(m, loaders['val'], device), c))
    if c['evaluate_test']:
        write_json(out / 'test_metrics.json', evaluate_det(frcnn_pairs(m, loaders['test'], device), c))
