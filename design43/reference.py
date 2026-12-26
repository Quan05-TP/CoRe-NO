"""Fixed-design controls using the exact 75-site input ordering.

The new experiments supervise only the sixteen interior changes and
do not have strip labels. The adapters retain the original architectures
and use this common outcome. The classical readers are fit separately.
"""
import numpy as np
import torch
from torch import nn
from . import aperture as A, waves as W,feedback as G
from relay35 import guard


def ordering():
    back,p,c,_=A.layout()
    assert np.array_equal(np.concatenate([p,c[:8]])[back],guard.addresses())
    return back


def data(base,device):
    data=np.concatenate([W.load(base/"physics",0)[0],G.load(base)])
    return torch.as_tensor(data,device=device)


def bank(x):
    # For transforms that estimate feature covariances, interleave
    # conditions on the training fold without using any held labels.
    back=torch.as_tensor(ordering(),dtype=torch.long,device=x.device)
    z=x.index_select(1,back)
    parts=z.chunk(12)
    assert all(len(block)==len(z)//12 for block in parts)
    return [torch.stack(parts,1).flatten(0,1).unsqueeze(1).contiguous()]


def classical(x,y,name):
    from continuum25 import numerical as N
    if name=="Nystrom" and not getattr(N,"_padded",False):
        from transport28 import blocks
        blocks.install(N)
        N._padded=True
    # The first ensemble estimates the law, the second is independent for
    # calibrating the mixing coefficients. Both are training data.
    train,val=[[(a.contiguous(),b.contiguous()) for a,b in zip(p.chunk(6),q.chunk(6))]
               for p,q in zip(x.chunk(2),y.chunk(2))]
    return (N.ridge,N.nystrom,N.stack)[N.NAMES.index(name)](train,val,guard.MODE)


def physical(x,stable=False):
    from continuum25 import acoustic
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):
        return acoustic.predict(x,guard.MODE,stable)


class Fixed(nn.Module):
    def __init__(self,kind,train):
        from span41 import pilot
        super().__init__()
        self.kind=kind
        self.enc=A.Encode()
        self.reader,_=pilot.create(kind,None if train is None else bank(train))
        self.register_buffer("core",torch.as_tensor(guard.D.I.CORE.copy(),dtype=torch.long))

    def forward(self,a):
        x=a.index_select(1,self.enc.back)
        p=self.reader(x)[0]
        return p.index_select(1,self.core)/40.

    def loss(self,x,picks=None):
        prediction=self(x[:,:75])
        unit=self.enc(x[:,:67])[2]
        target=x[:,355:]
        # Same scale as the grouped innovation-reader loss.
        den=.65*unit+.35*(.12*unit.square()+target.square().mean(1,keepdim=True)).sqrt()
        return ((prediction-target).square().mean(-1,keepdim=True)+(.004*unit).square()).sqrt().div(den).mean()


@torch.no_grad()
def evaluate(model,x,m,batch=512):
    from . import pilot as J
    model.eval()
    device=model.core.device
    out=torch.cat([model(torch.as_tensor(x[k:k+batch,:75],device=device))for k in range(0,len(x),batch)])
    assert torch.isfinite(out).all()
    print(model.kind,J.summary(x[:,355:],out.cpu().numpy(),m).round(6),flush=True)
    model.train()


def run(base,methods,device="cuda",steps=5120,batch=128,lr=.0013,seed=43537):
    from . import pilot as J
    torch.set_num_threads(2)
    train=data(base,device)
    x,m=W.load(base/"physics",1)
    for kind in methods:
        torch.manual_seed(seed)
        model=Fixed(kind,train).to(device)
        print(kind,sum(p.numel()for p in model.parameters()),flush=True)
        J.fit(model,train,steps=steps,batch=batch,lr=lr,every=1024,callback=lambda a,k:evaluate(a,x,m))
        del model


def other(base,device="cuda"):
    from . import pilot as J
    torch.set_num_threads(2)
    train=data(base,device)
    old=ordering()
    seen=train.index_select(1,torch.as_tensor(old,dtype=torch.long,device=device))
    x,m=W.load(base/"physics",1)
    v=np.ascontiguousarray(x[:,old])
    for name in ("Ridge","FullAKR","Nystrom","Trace","TraceJ0"):
        if name in ("Trace","TraceJ0"):
            pred=physical(v,name=="TraceJ0")
        else:
            f=classical(seen,train[:,355:],name)
            pred=f(torch.as_tensor(v,device=device)).cpu().numpy()
        assert np.isfinite(pred).all()
        print(name,J.summary(x[:,355:],pred,m).round(6),flush=True)
