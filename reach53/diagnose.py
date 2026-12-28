"""Decompose spatial error and quantify recoverable amplitude on development only."""
import numpy as np
import torch
from .frames import dct


def moments(y,p):
    # Columns {energy, prediction energy, alignment, stochastic error measure}
    # for the constant, linear-like, and remaining modes.
    basis=dct().astype(float)
    target=y.astype(float)@basis
    out=p.astype(float)@basis
    def stats(a,b):
        return [(a*a).sum(),(b*b).sum(),(a*b).sum(),
                np.linalg.norm(a-b,axis=1).sum(),np.linalg.norm(a,axis=1).sum()]
    return np.asarray([stats(target[:,s],out[:,s])for s in (
        slice(0,1),slice(1,3),slice(3,16),slice(1,16),slice(0,16))])


@torch.no_grad()
def panel_stats(net,panel,cap=512):
    table={}
    device=next(net.parameters()).device
    net.eval()
    for key,records in panel.items():
        packet=torch.cat([x for x,*_ in records]).to(device)
        out=torch.cat([net(z)[:,0].cpu()for z in packet.split(cap)]).numpy()
        summary={}
        for _,y,pitch,layout in records:
            a,out=out[:len(y)],out[len(y):]
            block=moments(y,a)
            tag="cross"if layout.back==5 else str(layout.gap)
            for name in [tag,tag+"/"+str(pitch)]+([] if tag=="cross" else ["all"]):
                summary[name]=summary.get(name,0.)+block
        assert len(out)==0
        table[key]={k:a.tolist()for k,a in summary.items()}
    return table


def explain(stats):
    """Reduction in squared error, best pooled gain, normalized time-domain RMS."""
    T,P,D,R,S=np.moveaxis(np.asarray(stats),-1,0)
    T=np.maximum(T,1.e-30)
    P=np.maximum(P,1.e-30)
    return dict(gain=(2.*D-P)/T,alignment=D/np.sqrt(P*T),
                rms=R/np.maximum(S,1.e-30),amplitude=np.sqrt(P/T),
                slope=D/P,oracle=D*D/(T*P))
