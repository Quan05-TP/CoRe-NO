"""Independent simulation populations with a shared exposure budget."""
from contextlib import contextmanager
import torch
from inverse29 import generators
from continuum25 import calibrate as C, intake as I
from . import scenes,rollout


@contextmanager
def exact():
    a,b=torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32=a
        torch.backends.cudnn.allow_tf32=b


def fill(data,samples,stride,offset):
    result=data[offset::stride]
    index=torch.arange(len(result),device=data.device)%len(samples)
    result.copy_(samples.index_select(0,index))


def mix(data,mode,n=131072,m=12288,seed=1560793):
    # Spend 1/8 of each draw on analytic sources. An additional
    # 1/8 of thermal quartets uses direct short-time integration.
    # Keep position, draw order, number of rows and every pairing.
    device=data[0].device
    with exact():
        table=scenes.mix(data,mode,n,seed)
        add=rollout.generate(mode,m,device,7349329)
        fill(table[2],add,8,1)
    return table


def source(mode,cal,device):
    x,_,y,_=cal
    old=torch.cat([x,y],1).view(3,8,24,32,4,91)[:,:,:,:,0]
    with exact():
        draws=scenes.bank(mode,6144,device,8126291)
        draws+=[rollout.generate(mode,6144,device,1699341),
                generators.bank(mode,6144,device,8291513)[1]]
    more=torch.stack([torch.cat([v[:,0,:75],C.core(v[:,0,75:])],1)for v in draws])
    support=torch.cat((old[:,:,:4].reshape(-1,91),more[:,:1024].reshape(-1,91)))
    remain=torch.cat((old[:,:,4:].reshape(-1,91),more[:,1024:].reshape(-1,91)))
    table=torch.cat([support,remain])
    assert len(table)==49152 and len(support)==8192 and torch.isfinite(table).all()
    return table[:,:75].contiguous(),table[:,75:].contiguous(),len(support)
