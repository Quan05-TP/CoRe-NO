"""Equal-source seed checks on local simulations. No reserved records here."""
import numpy as np
import torch
from . import choice as X,designs as D,reference as V,diversity as E,clock as C,transport as T

DIRECT=("OrderDense","Cone","OrderHybrid","Window","Regress","Conv","Fourier","DeepONet",
        "Attention","March","Branch","Chart","TravelBig","SymWide")


def create(key,bank):
    if callable(key):return key(bank)
    if key in DIRECT:return V.Fixed(key,bank)
    arms=dict(Repeat=0,Diagonal=1,Bridge=2,Position=3)
    if key in arms:return X.Choice(bank,key,fixed=arms[key])
    if key in ("Choice","NoSpace","NoMotion","NoPhase","NoFlux"):
        return X.Choice(bank,key)
    if key.startswith("Dense"):
        from . import controls
        return controls.create(key,bank)
    from . import junction
    return junction.create(key,bank)


@torch.no_grad()
def predict(net,a,mode="Learned",forced=None):
    x=a[:,:67]
    if isinstance(net,V.Fixed):
        w=T.Queries(a[:,67:])
        z=D.ask4(w.ask,torch.arange(8,device=x.device)[None].expand(len(x),-1))
        assert w.design().shape[-1]==8
        return net(torch.cat([x,z],1)),None,None
    if net.fixed is not None:mode=net.fixed
    if isinstance(mode,int):
        forced=torch.full((len(x),),mode,device=a.device,dtype=torch.long)
    w=T.Queries(a[:,67:])
    j,v,_,_=D.access(net,x,w.ask,mode,forced)
    assert torch.equal(w.design(),net.sensor.plan[j])
    y,_,risk=net.estimate(x,v,j)
    return y,j,risk


@torch.no_grad()
def evaluate(net,x,m,arm,extra=True):
    net.eval()
    device=next(net.parameters()).device
    a=torch.as_tensor(x[:,:355],device=device)
    fixed=isinstance(net,V.Fixed)or net.fixed is not None
    modes=("Learned",)if fixed or not extra else ("Learned","Static","Open","Cap",0,1,2,3)
    if not fixed and hasattr(net,"options")and extra:modes+=net.options
    for mode in modes:
        rows=[predict(net,b,mode)for b in a.split(384)]
        p=torch.cat([v[0]for v in rows]).cpu().numpy()
        assert np.isfinite(p).all()
        value=E.measure(x,p,m)
        hist=[]
        if not fixed:
            js=torch.cat([v[1]for v in rows]).cpu().numpy()
            for g in np.split(js,[1728,3456,5760]):
                hist.extend(np.bincount(g,minlength=4).tolist())
        name="Only"if fixed else str(mode)
        print("Dev",net.kind,arm,name," ".join("%.6f"%z for z in value),*hist,flush=True)
    net.train()


def run(base,names,seed=43537,steps=8192,limit=48.,lr=.00054,device="cuda",extra=True,save=()):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    bank=E.bank(base,device)
    print("bank",bank.shape,seed,steps,limit,lr,flush=True)
    x,m=E.sample(base,device)
    pins=set()
    for name in names:
        net,meta,states=C.fit(lambda:create(name,bank),bank,seed,limit=limit,fixed=steps,
                              lr=lr,quantum=128,maximum=65536,device=device)
        pins.add(meta["draw"])
        assert len(pins)==1
        print("Model",net.kind,meta["parameters"],meta["draw"][:16],meta["used"],flush=True)
        for arm in ("fixed","time"):
            net.load_state_dict(states[arm])
            evaluate(net,x,m,arm,extra)
        if net.kind in save:torch.save(states["fixed"],base/f"source_{net.kind}_{seed}.pt")
        del net,states
