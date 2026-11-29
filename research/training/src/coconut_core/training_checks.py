"""Synthetic single optimizer step; no dataset, no pretrained download, no output overwrite."""
import torch
from .baseline_config import CLASSIFIERS

def check_step(name,c,device):
    s=c['size'];torch.manual_seed(c['seed'])
    if name in CLASSIFIERS:
        from src.coconut_cls.models.factory import classifier
        m=classifier(name,pretrained=False).to(device).train()
        fn=lambda:torch.nn.functional.cross_entropy(m(torch.rand(1,3,s,s,device=device)),torch.tensor([1],device=device))
    elif name=='fasterrcnn_vgg16':
        from src.coconut_det.models.fasterrcnn import detector
        m=detector(s,pretrained=False,attention=c['fasterrcnn_paper_attention']).to(device).train()
        fn=lambda:sum(m([torch.rand(3,s,s,device=device)],[{'boxes':torch.tensor([[100.,100.,300.,300.]],device=device),'labels':torch.tensor([1],device=device)}]).values())
    else:raise ValueError('YOLO uses native one-epoch smoke training; no synthetic trainer check here')
    opt=torch.optim.SGD([p for p in m.parameters() if p.requires_grad],lr=0.001)
    scaler = torch.amp.GradScaler(
        'cuda',
        enabled=device.type == 'cuda' and c['amp'],
        init_scale=128.0
    )

    opt.zero_grad(set_to_none=True)
    if device.type=='cuda':torch.cuda.reset_peak_memory_stats(device)
    with torch.amp.autocast('cuda',enabled=device.type=='cuda' and c['amp']):loss=fn()
    assert torch.isfinite(loss)
    scaler.scale(loss).backward();scaler.unscale_(opt)
    grads=[p.grad for p in m.parameters() if p.grad is not None]
    if not grads or not all(torch.isfinite(g).all() for g in grads):raise RuntimeError('Missing/nonfinite gradients')
    scaler.step(opt);scaler.update()
    print(f'{name}: synthetic forward/backward/SGD step PASS loss={loss.item():.5f} peak MiB={torch.cuda.max_memory_allocated(device)/1048576 if device.type=="cuda" else "CPU"}')
