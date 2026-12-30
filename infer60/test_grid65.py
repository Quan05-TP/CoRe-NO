"""Exercise the complete ranking grid and the disjoint CPU audit with fake answers."""
import sys
import torch
import numpy as np
from reach53.budget import configure
from reach53.aperture import make_packet
from .ledger65 import MODEL,STRATEGY,NAMES,SLOTS,EXPANDED,GAPS
from .forecast65 import runnet,diagnostic
from .reduce65 import risks,measures,tt
from .audit65 import direct,compare
from .select65 import operator,PRIMARY


@torch.no_grad()
def test(device):
    configure()
    torch.manual_seed(382559)
    rng=np.random.default_rng(195533)
    dist=[7,5,12,8,4,12]
    n=sum(dist)
    group=np.repeat(np.arange(len(dist)),dist)
    net=operator(PRIMARY).eval().to(device)
    starts=np.cumsum(dist)-dist
    for g in GAPS:
        input_data=rng.normal(size=(n,6,75)).astype("f")
        input_data[:,1:,:27]=input_data[:,:1,:27]
        input_data[:5]=0.
        packet=tt(np.stack([make_packet(input_data[:,k],k,g,np.ones(n))for k in range(6)],1),
                     torch.float32,device)
        pred=runnet(net,packet)
        feat=diagnostic(net,packet,pred)
        assert torch.isfinite(feat).all() and bool(torch.isfinite(pred).all())
        a=rng.integers(0,6,size=(n,len(STRATEGY)))
        for j,k in enumerate(NAMES):a[:,STRATEGY.index(k)]=j
        x=rng.normal(size=(n,len(MODEL),6,16))
        x[:,MODEL.index("Zero")]=0.
        x[:,0]=pred.cpu().numpy()
        y=rng.normal(size=(n,16))
        y[:8]=0.
        data=tt(x,device=device)
        labels=tt(y,device=device)
        pick=tt(a,torch.long,device)
        e,paid,v=risks(data,labels,pick,group,len(dist))
        q=direct(lambda k:x[:,:,k],y,a.astype("u1"),starts)
        receipt=compare(q,{k:u.cpu().numpy()for k,u in v.items()})
        z=np.zeros((n,20),"d")
        z[np.arange(n),a[:,0]]=1.
        summary,bins,plans,strata=measures(dict(gap=g),data,labels,pick,e,paid,tt(z,device=device),
                                              feat.double(),np.arange(n)%3)
        assert np.isfinite(list(summary.values())).all() and len(bins)==36
        assert receipt["points"]==len(MODEL)*len(STRATEGY)+len(EXPANDED)
        print("synthetic grid",g,receipt,len(plans),len(strata),flush=True)
        q["grid"][0,1,2,0]+=.1
        try:compare(q,{k:u.cpu().numpy()for k,u in v.items()})
        except ArithmeticError:pass
        else:raise AssertionError("failed to flag modified prediction")
    print("passed_grid65",device)


if __name__=="__main__":
    test(sys.argv[1])
