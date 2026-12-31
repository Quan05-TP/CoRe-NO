"""Attribute failures on the opened H76-H79 data. Target oracles are diagnostics."""
from pathlib import Path
import sys,torch,numpy as np
from . import dev105 as dev,operator105 as op,resolve_dev88 as data
from . import rule84 as r,history88 as net,bridge89 as b,opened80 as old
from .registry import table,ar
from .report69 import archive
from .design80 import rms,ctr


def norm(x):return x.square().mean(-1).sqrt()


def score(z,y):
    return float(norm(z-y).sum()/norm(y).sum())


@torch.no_grad()
def run(home,root):
    torch.set_num_threads(2)
    rows=[]
    detail=[]
    for n,g,args,dc,y in data.setup(home):
        x,g,k,f,u,t=args
        scale=x[1][:,20:]
        z,v,L=dev.load(home,n,g)
        free=op.conditional(z,v,L,scale,g)
        candidate=ctr(z[:,:,:,0])
        y=ctr(y.double())
        target=norm(y)
        T=target.sum()
        m=free["values"][:,:,0]
        unc=free["summary"]
        gate=free["w"]
        kn=data.tensors(home/"spectral102a"/f"{n}{g}.npz","pred","diag")
        historic=r.solve(*x)[0]
        probs=[]
        num=norm(candidate-y[:,:,None])
        best=num.amin(-1)
        angle=(m*y).mean(-1)/(rms(y)*rms(m))
        cor=(candidate*y[:,:,None]).mean(-1)/(rms(y)[:,:,None]*rms(candidate))
        for j in range(8):
            chart=net.read(home/"history88a",n,g,j,"time")
            out,ds=b.evaluate(*args,chart)
            basic=op.spatial(x,g,k,out,ds,historic,*kn,chart)[0]
            pred=op.component(free,basic)
            simple=op.component(free,basic,op=False)
            change=pred-basic
            e=norm(pred-y)
            c=norm(basic-y)
            ref=norm(m-y)
            # Answer-informed lower envelopes isolate selection from model
            # inadequacy. These are deliberately unattainable controls.
            def blend_oracle(proposal):
                d=proposal-basic[:,:,None]
                loss=y-basic
                gain=((d*loss[:,:,None]).sum(-1)/d.square().sum(-1).clamp_min(1.e-200)).clamp(0.,1.)
                resid=norm(loss[:,:,None]-d*gain[...,None])
                return resid.amin(-1)
            optim=blend_oracle(candidate)
            convex=blend_oracle(m[:,:,None])
            zero=torch.minimum(target,c)
            actual=norm(change)
            def ratio(a):return float(a.sum()/T)
            def weighted(a):return ratio(target*a)
            def med(a):
                idx=target>0.
                return float(a[idx].median())
            # Weighted rejection sequence to identify where support vanishes.
            valid=(unc[...,0]<.003)
            held=valid&(unc[...,1]<.44)
            now=held&(unc[...,2]<.014)
            clock=now&(unc[...,3]>.5)
            yes=gate>=.5
            row=dict(panel=n,gap=g,slot=j,n=len(y),ticks=y.size(1),target=float(T),
                baseline=ratio(c),actual=ratio(e),simple=score(simple,y),raw=ratio(ref),
                zero_oracle=ratio(zero),best_candidate=ratio(best),hard_oracle=ratio(torch.minimum(best,c)),
                mean_oracle=ratio(convex),blend_oracle=ratio(optim),gain=ratio(c-e),
                movement=ratio(actual),alignment=weighted(angle),max_align=weighted(cor.amax(-1)),
                fit=weighted(valid),held=weighted(held),now=weighted(now),clock=weighted(clock),
                used=weighted(yes),avg_gate=weighted(gate),fit_med=med(unc[...,0]),
                hold_med=med(unc[...,1]),now_med=med(unc[...,2]),peak=med(unc[...,3]),
                uncertainty=med(unc[...,6]),coherent=weighted(unc[...,17]),
                width=weighted(free["dim"]),exposure=med(ds[...,16]))
            rows.append(row)
            probs.append(row)
            if j==0:
                for lo,hi in ((0.,.01),(.01,.1),(.1,.5),(.5,.9),(.9,1.00001)):
                    h=(gate>=lo)&(gate<hi)
                    detail.append(dict(panel=n,gap=g,lo=lo,hi=hi,n=int(h.sum()),
                         target=float(target[h].sum()),baseline=float(c[h].sum()),actual=float(e[h].sum()),
                         raw=float(ref[h].sum()),best=float(best[h].sum()),oracle=float(optim[h].sum())))
        def avg(k):return np.mean([q[k]for q in probs])
        print(n,g,*["%.4f"%avg(k) for k in ("baseline","actual","raw","best_candidate","mean_oracle",
                 "blend_oracle","fit","held","now","clock","avg_gate","alignment","max_align")],flush=True)
    assert len(rows)==192 and len(detail)==120
    table(root/"development.csv",rows)
    table(root/"bins.csv",detail)
    archive(home,root,["development.csv","bins.csv"],"pack107_")


if __name__=="__main__":
    target,path=sys.argv[1:]
    run(Path(path),Path(target))
