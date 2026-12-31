"""Check quadratic optimality, measured error differences and packet isolation."""
from pathlib import Path
import sys,torch,time
from . import qp129 as m,dev129 as z
from .registry import table,ar
from .design80 import ctr,rms


def verify():
    torch.manual_seed(138481)
    n=32768
    p=torch.randn(n,2,6,dtype=torch.float64)
    p[:256,1]=p[:256,0]*.89
    p[256:512,1]=-p[256:512,0]
    p[512:768]=0.
    H=p@p.transpose(1,2)+.00001*torch.eye(2,dtype=torch.float64)
    limits=torch.rand(n,2,dtype=p.dtype)
    limits[:256,0]=0.
    lower=torch.randn(n,2,dtype=p.dtype)
    u,v,w=H[:,0,0],H[:,1,1],H[:,0,1]
    x,y,g=m.optimal(*lower.unbind(-1),u,v,w,*limits.unbind(-1))
    mov=torch.stack((x,y),-1)
    grad=lower-torch.einsum("bij,bj->bi",H,mov)
    residual=(torch.minimum(limits,(mov+grad).clamp_min(0.))-mov).abs().max()
    err=(g-((lower+grad)*mov).sum(-1)).abs().max()
    assert residual<1.e-8 and err<1.e-8 and g.min()>=0.
    print("quadratic",residual.item(),err.item(),flush=True)
    return dict(terms=n,residual=residual.item(),value=err.item())


def check(root,home):
    torch.set_num_threads(1)
    start=time.time()
    proof=verify()
    results=[]
    for k in ("H53","Current117"):
        for n in z.d.ALL:
            for g in z.GAPS:
                parts,y,s=z.inputs(home,n,g,0,k,"time")
                torch.manual_seed(11913)
                model=m.Policy()
                param=list(model.parameters())
                with torch.no_grad():
                    pred,z0=model(parts,True)
                    order=torch.randperm(len(s))[:64]
                    trial=model([a[order]for a in parts])
                    alone=torch.cat([model([a[t:t+1]for a in parts])for t in order[:12]])
                    peak=(trial-pred[order]).abs().max()
                    single=(alone-pred[order[:12]]).abs().max()
                    inv=model([(-a if j<3 else a)for j,a in enumerate(parts)])
                    odd=(pred+inv).abs().max()
                    stem,D,R,x,b,m1,m2,r1,r2,u,v,w,aa,bb,margin,gain=z0
                    proposal=ctr(stem.sum(1))
                    move=pred-proposal
                    norm=m.a.energy(move)
                    raw=m.a.energy(x[...,None]*D+b[...,None]*R).sum(1)
                    orth=(norm-raw).abs().max()
                    assert max(peak,single,odd,orth)<.0001
                    assert margin.min()>=0. and (b>=0.).all()and (x>=0.).all()
                row,_=z.batch((parts,y,s))
                value=m.loss(model,row)
                value.backward()
                assert all(a.grad is not None and a.grad.isfinite().all()for a in param)
                results.append(dict(panel=n,gap=g,method=k,samples=len(s),batch=float(peak),
                   single=float(single),odd=float(odd),orthogonal=float(orth),loss=float(value.detach())))
    table(root/"tests.csv",results)
    ar.put(root/"solver.json",proof)
    print("end",len(results),{k:max(r[k]for r in results)for k in ("batch","single","odd","orthogonal")},time.time()-start,flush=True)


if __name__=="__main__":
    dest,path=sys.argv[1:]
    check(Path(dest),Path(path))
