"""Independent implementations for the graph, Fourier and history checks."""
from pathlib import Path
import torch,numpy as np,sys
from . import control113 as c, basis91 as x,train113 as tr,train111 as mt
from .registry import ar,table
from torch.nn.functional import gelu


def verify(root,home):
    torch.set_num_threads(1)
    torch.manual_seed(113307)
    records=[]
    def record(k,x,limit=1.e-5):
        y=float(x.abs().max())
        print(k,y,flush=True)
        assert np.isfinite(y) and y<=limit,(k,y)
        records.append(dict(check=k,value=y,limit=limit))
    assert (tr.SEED,tr.LIMIT,tr.UPDATES,tr.CUTS,tr.SIZE,tr.CACHE)==(
           mt.SEED,mt.LIMIT,mt.UPDATES,mt.CUTS,mt.SIZE,mt.CACHE)
    _,cos,sin,mu,graph=c.fields()
    record("edge_sums",graph.sum(-1)-1.)
    # Independent signed-frequency expansion including explicit conjugates.
    spec=c.Spectral(12).double()
    r=mu.double()
    inp=torch.randn(2,49,12,dtype=torch.double)
    z=spec.norm(inp)
    out=spec(inp,cos.double(),sin.double(),r[:,None])
    V=torch.complex(cos.double(),sin.double())
    L=torch.view_as_complex(spec.freq.contiguous())
    X=V.conj().transpose(-1,-2)@z.to(V.dtype)
    A=torch.einsum("bmc,mch->bmh",X,L)
    U=V[:,:,:1]@A[:,:1]
    W=V[:,:,1:]@A[:,1:]
    ref=inp+gelu(spec.local(z)+(U+W+W.conj()).real/49.)
    record("complex",out-ref,1.e-6)
    data=home/mt.CACHE/"0"
    rows=[]
    for j in (0,12,-1,-2):
        meta=ar.get(data/"choice.json")[j]
        u=ar.load(data/f"choice_{meta['group']}.npz",meta['sha'])["raw"]
        rows.append(torch.as_tensor(u[:16]))
    batch=torch.cat(rows)
    assert tuple(batch.shape)==(64,x.ROW)
    for arm in c.ARMS:
        torch.manual_seed(11235)
        model=c.make(arm)
        v=x.loss(model,batch,0.)
        v.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        with torch.no_grad():
            q=batch[:,:x.F].clone()
            a=model(q)
            record(arm+"_batch",torch.cat([model(b)for b in q.split(13)])-a)
            record(arm+"_center",a.mean(-1))
            raw,features,p,y,h=x.read(q)
            # Historical surplus data outside every current packet have
            # a direct path through the adapter for all methods.
            h[:,:,65:79]*=-1
            delta=(model(q)-a).abs().max()
            assert delta>1.e-9 and delta.isfinite()
            q=batch[:,:x.F].detach().clone().requires_grad_()
        grad=torch.autograd.grad(model(q)[:,0].sum(),q)[0]
        hist=grad[:,x.p.FEAT:x.F].unflatten(1,(20,203))
        assert torch.isfinite(grad).all()
        assert (hist.abs().sum((0,2))>0.).all()
        print(arm,sum(p.numel()for p in model.parameters()),float(delta),flush=True)
    table(root/"checks.csv",records)
    print("end",len(records),flush=True)


if __name__=="__main__":
    root,path=sys.argv[1:]
    verify(Path(root),Path(path))
