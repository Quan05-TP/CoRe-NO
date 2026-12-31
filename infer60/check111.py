"""Sanity checks for signed lagged identification and packet isolation."""
from pathlib import Path
import sys,torch,numpy as np
from . import moment111 as m,review111 as rev,basis91 as x
from .registry import ar,table


def verify(root,home):
    torch.manual_seed(1110001)
    torch.set_num_threads(1)
    stats=[]
    def add(k,v,ceil):
        q=float(v)
        print(k,q,ceil,flush=True)
        assert np.isfinite(q) and 0<=q<=ceil
        stats.append(dict(check=k,value=q,limit=ceil))
    a,b,mask=m.index("Moment111")
    assert (a//5==b//5).all()
    assert torch.equal(b-a,torch.repeat_interleave(torch.arange(1,4),torch.tensor((16,12,8))))
    unit=lambda *shape:torch.randn(*shape,dtype=torch.double)
    B,D=128,5
    v=unit(B,1,20,D*2)
    q=unit(B,1,1,D*2)
    p=unit(B,1,1,D*2)
    y=m.apply(v,p)
    # Exact recovery with nonzero moment in one or more lags.
    predict=lambda z,r,t,l:m.estimate_iv(z,r,t,q,l,a,b,mask.double())
    true=m.apply(q,p)
    pred,diag=predict(v,v,y,0.)
    add("exact",(pred-true).abs().max(),1.e-10)
    add("relevance",(diag[...,0:D]-1.).clamp_min(0.).max(),1.e-12)
    score=.13*torch.ones_like(diag[...,0:D])
    other,confidence=predict(v,v,y,score)
    frac=confidence[...,-D:]
    add("ridge scaling",(other-true*torch.cat((frac,frac),-1)).abs().max(),1.e-10)
    zero,weak=predict(0.*v,v,y,score)
    add("weak",zero.abs().max()+weak.abs().max(),0.)
    # An omitted driver aligned with the regressors gives a perfect
    # moment fit under a wrong response law, even at all three lags.
    spurious,_=predict(v,v,-y,0.)
    add("confounding",(spurious+true).abs().max(),1.e-10)
    assert (spurious-true).abs().mean()>.1
    data=home/"cross91a"/"0"
    bank=[]
    for j in (0,-1):
        row=ar.get(data/"choice.json")[j]
        u=ar.load(data/f"choice_{row['group']}.npz",row['sha'])["raw"]
        bank.append(torch.as_tensor(u[:32]))
    batch=torch.cat(bank)
    assert batch[:32,-1].sum()==0 and batch[32:,-1].sum()==32
    query=batch[:,:x.F]
    counts=[]
    for k in m.ARMS:
        torch.manual_seed(93945)
        model=m.make(k)
        counts.append(sum(w.numel()for w in model.parameters()))
        loss=x.loss(model,batch,0.)
        loss.backward()
        assert all(w.grad is not None and torch.isfinite(w.grad).all()for w in model.parameters())
        with torch.no_grad():
            y=model(query)
            alt=torch.cat([model(t)for t in query.split(7)])
            add(k+"_batch",(y-alt).abs().max(),1.e-5)
            add(k+"_center",y.mean(-1).abs().max(),1.e-5)
            # Invert the sign of every measurement and each supplied
            # signed proposal, preserving the invariant summaries.
            neg=query.clone()
            raw,e,p,yy,h=x.read(query)
            v=torch.cat((-raw,e,-p.flatten(2)),-1)
            neg=torch.cat((v[:,:20].flatten(1),-yy.flatten(1),v[:,20],-h.flatten(1)),1)
            add(k+"_odd",(model(neg)+y).abs().max(),1.e-5)
            if k=="Moment111":
                fix=model
                side=rev.interventions(fix,query)
                add("restore",(fix(query)-y).abs().max(),1.e-6)
                assert all(torch.isfinite(a).all()for a in side)
            if k in ("Shuffled111","Reverse111","Coincident111"):
                idx=("Shuffled111","Reverse111","Coincident111").index(k)
                add(k+"_intervention",(side[idx]-y).abs().max(),1.e-6)
    assert len(set(counts))==1
    print("parameters",counts,flush=True)
    table(root/"checks.csv",stats)
    print("end",len(stats),flush=True)


if __name__=="__main__":
    dest,path=sys.argv[1:]
    verify(Path(dest),Path(path))
