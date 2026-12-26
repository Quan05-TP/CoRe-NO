"""Run only against earlier data and synthetic checks used by screen.decisions."""
import numpy as np
import torch
from . import pilot,admissible as A,witness as W
from . import duality as D
from .screen import write


def radius(phi,p,truth,batch=512):
    n=len(truth)
    features,scale=phi
    b,v=A.matrix(p,truth,scale)
    records=[]
    for q in features[n:].split(batch):
        w,idx,u=A.P.nearest(q,features[:n],144,.91)
        rho=(.008+.0084*u+.048*w.square().sum(1,True)).clamp_max(.4)
        cases=v[idx]
        h=A.choose(cases,w,rho)
        proposal=A.margin.evaluate(cases,h[:,:4])[0]
        nominal=A.margin.evaluate(cases,torch.ones_like(h[:,:4]))[0]
        r=D.solve(cases,w)
        selected=D.radius_gain(proposal,w)
        native=D.radius_gain(nominal,w)
        active=h[:,7:8]>0.
        assert ((selected>rho-1.e-10)|(~active)).all()
        bound=torch.maximum(torch.maximum(native,selected),r.lower)
        assert (bound<=r.upper+1.e-8).all()
        records.append(torch.cat([rho,bound,r.upper,selected,native,h],1))
    out=torch.cat(records)
    action=(b[n:]*out[:,5:9,None]).sum(1)*scale[n:]
    return out.cpu().numpy(),action.cpu().numpy()


def stats(table,y,p,a):
    rho,low,high,sel,native=table[:,:5].T
    generic=low>rho+1.e-9
    off=high<rho-1.e-9
    certain=(high-low<1.e-7)
    chosen=table[:,12]>0.
    assert not np.any(chosen&off)
    norm=lambda v:np.sqrt((v*v).mean(-1))
    actual=norm(y)-norm(y-a)
    def avg(x):return float(np.mean(x))
    def skill(x):return float(100*x.sum()/norm(y).sum())
    def quantile(x,q=.5):
        return float(np.sort(x)[int((len(x)-1)*q)])
    return dict(n=len(y),bracket=avg(certain),strict=avg(generic),impossible=avg(off),
                undecided=avg(~generic&~off),nativeRobust=avg(native>rho+1.e-9),
                active=avg(chosen),skipped=avg(generic&~chosen),
                selectedWin=avg(actual[chosen]>0.)if chosen.any()else "",
                claimedWin=avg(table[chosen,9])if chosen.any()else "",
                medianKL=quantile(rho),medianBound=quantile(low),p10Bound=quantile(low,.1),
                skill=skill(actual),native=skill(norm(y)-norm(y-p)),
                falseNative=avg((norm(y-p)>=norm(y))&(native>rho+1.e-9)),
                noMovement=avg(norm(y)==0.))


@torch.no_grad()
def run(args,d38,dest,models=("Cone","Chart","Conv")):
    torch.set_num_threads(1)
    x,Y,k=pilot.data_for_tests(args,d38/"development.npz",extended=True)
    y=Y[:,pilot.data.I.CORE].astype(float)
    ix=np.arange(len(x))
    tags,ixfirst=np.unique(k,return_index=True)
    first=np.zeros(len(x),int)
    for a in ixfirst:first[k==k[a]]=a
    train=(ix>=12768)&(((ix-first)//80)%2==0)
    seq=np.r_[ix[train],ix[~train]]
    v=torch.as_tensor(x[seq],device='cuda',dtype=torch.double)
    n=int(train.sum())
    truth=torch.as_tensor(y[seq[:n]],device='cuda')
    bank=W.prepare(n=128,m=144,device='cuda')
    bench=W.predict(v,bank)
    print("witness",v.shape,n,flush=True)
    y,k=y[seq[n:]],k[seq[n:]]
    scores=[]
    for name in models:
        p=np.load(d38/"more"/(name+"_3801011.npz"))["fixed"][seq]
        t=torch.as_tensor(p,device="cuda",dtype=torch.double)
        z,a=radius(A.key(v,t,bench),t,truth)
        print(name,z.shape,flush=True)
        for label in pilot.KEYS+("Images","Torus","Simulation","History"):
            if label=="Simulation":m=seq[n:]>=12768
            elif label=="History":m=seq[n:]<12768
            else:m=np.char.startswith(k,label)
            s=stats(z[m],y[m],p[n:][m],a[m])
            scores.append(dict(model=name,panel=label,**s))
            if label in ("H31Mantle2","H31Devito","Simulation","History"):
                print(label,*[round(s[j],4)for j in ("strict","impossible","active",
                    "selectedWin","claimedWin","skill")],flush=True)
    write(dest,scores)
