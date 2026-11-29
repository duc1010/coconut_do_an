import random
import numpy as np
import pytest
import torch
from torch.utils.data import TensorDataset,DataLoader
from src.coconut_core.training_state import EpochState,train_epoch,group_sizes
from src.coconut_core.benchmark import benchmark_batches


def test_accumulation_partial_group():
    torch.manual_seed(3)
    ds=TensorDataset(torch.randn(7,4),torch.randn(7,1))
    model=torch.nn.Linear(4,1);ref=torch.nn.Linear(4,1);ref.load_state_dict(model.state_dict())
    d=torch.device('cpu');loss=lambda m,b,d:(torch.nn.functional.mse_loss(m(b[0]),b[1]),len(b[0]))
    for m,bs,acc in [(model,2,3),(ref,6,1)]:
        opt=torch.optim.SGD(m.parameters(),lr=.1)
        train_epoch(m,DataLoader(ds,batch_size=bs),opt,torch.amp.GradScaler('cuda',enabled=False),d,False,acc,loss)
    for a,b in zip(model.parameters(),ref.parameters()):torch.testing.assert_close(a,b)
    assert list(group_sizes(7,2,3))==[6,1]


def test_resume_optimizer_rng_history(tmp_path):
    d=torch.device('cpu');c={'epochs':3};m=torch.nn.Linear(2,1);o=torch.optim.Adam(m.parameters());sc=torch.amp.GradScaler('cuda',enabled=False)
    m(torch.ones(1,2)).sum().backward();o.step()
    s=EpochState(m,o,sc,c,tmp_path,'toy',False,d)
    s.finish(1,{'epoch':1,'train_loss':1.},.5,1.5)
    expected=(random.random(),np.random.rand(),torch.rand(2))
    (tmp_path/'history.csv').write_text('corrupt')
    m2=torch.nn.Linear(2,1);o2=torch.optim.Adam(m2.parameters());s2=EpochState(m2,o2,sc,c,tmp_path,'toy',True,d)
    assert s2.start==2 and s2.best==.5 and s2.elapsed==1.5
    assert random.random()==expected[0] and np.random.rand()==expected[1]
    torch.testing.assert_close(torch.rand(2),expected[2])
    for a,b in zip(m.parameters(),m2.parameters()):torch.testing.assert_close(a,b)
    assert len(o2.state)==len(o.state)>0
    assert 'train_loss' in (tmp_path/'history.csv').read_text()
    s2.finish(2,{'epoch':2,'train_loss':.9},.4,1.)
    assert torch.load(tmp_path/'best.pth',weights_only=True)['epoch']==1
    assert torch.load(tmp_path/'last.pth',weights_only=True)['epoch']==2
    with pytest.raises(ValueError):EpochState(m2,o2,sc,{'epochs':9},tmp_path,'toy',True,d)


def test_benchmark_cpu():
    m=torch.nn.Linear(2,1).eval();r=benchmark_batches(m,torch.zeros(1,2),torch.device('cpu'),1,3)
    assert r['fps']>0 and r['peak_cuda_allocated_mib'] is None
