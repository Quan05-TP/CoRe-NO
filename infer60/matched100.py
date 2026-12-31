"""Two cost controls for the continuous scale experiment.

Frozen uses the same optimizer and projected fit with the dilation
derivative disabled. Extra spends more fixed-grid compute on an
additional high resolution dictionary. The two controls answer different
questions. No target data, case number or scale metadata enter infer.
"""
from pathlib import Path
from functools import lru_cache
import sys,time,torch,numpy as np
from . import offgrid99 as sim, scale99 as w, double97 as a,state94 as s
from .design80 import rms,ctr
from .registry import table
from reach53.budget import configure,clock

EXTRA=(141.,155.,171.,186.,162.)
ARMS=("Floating","Frozen","Extra")


class Static(w.Single):fit_scale=False
class Twin(w.Pair):fit_scale=False


@lru_cache(None)
def fixed(g,device,l,pair):return (Twin if pair else Static)(g,device,l)


def frozen(h,q,g,l,pair):
    modes=a.MODES if pair else s.MODE
    options=tuple(range(len(a.FORMS)if pair else 4))
    z,v,L=fixed(g,h.device,l,pair).adapt(h,q,modes,options,l)
    torch.testing.assert_close(L,L.new_full(L.shape,l),atol=1.e-10,rtol=1.e-12)
    return z,v,L


@torch.no_grad()
def run(home,root,i):
    configure()
    assert torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    t0=clock("cuda")
    law=sim.FAMILIES[i]
    out=[]
    for gap in sim.GAPS:
        for k,length in enumerate(sim.ACTUAL):
            cases=[]
            for j,width in enumerate((4.8,8.,12.,16.)):
                seed=sim.SEED+10000*i+50000*gap+100*k+j
                cases.append(sim.draw(seed,law,gap,length,width))
            h,q,y,t=[torch.tensor(np.stack(x),device="cuda")for x in zip(*cases)]
            h,q=h.float(),q.float()[:,None]
            y=ctr(y)
            if not k:
                for call in (w.estimate,frozen):
                    for pair in (False,True):
                        call(h[:2],q[:2],gap,155.,pair)
            for m in range(len(ARMS)):
                arm=ARMS[(m+i+k)%3]
                start=clock("cuda")
                active=arm!="Extra"
                anchors=w.ANCHORS if active else EXTRA
                fn=frozen if arm=="Frozen"else w.estimate
                res=[sim.infer(z,f,gap,active,anchors,estimator=fn)
                     for z,f in zip(h.split(2),q.split(2))]
                duration=clock("cuda")-start
                pred,diag,L,keep,legacy,pick=map(torch.cat,zip(*res))
                err=rms(pred[:,0]-y)
                ref=rms(legacy[:,0]-y)
                den=rms(y)
                print("checked",law,gap,length,arm,round(float(err.sum()/den.sum()),4),
                      int(keep.sum()),round(duration,2),round(clock("cuda")-t0,1),flush=True)
                for j in range(sim.REPS):
                    v=diag[j,0]
                    out.append(dict(law=law,gap=gap,length=length,arm=arm,sample=j,
                        seconds=duration/sim.REPS,estimate=float(L[j,0]),delay=int(t[j]),
                        elapsed=int(v[6]),mode=int(v[-1]),chosen=int(pick[j,0]),keep=int(keep[j,0]),
                        residual=float(v[3]),validation=float(v[4]),packet=float(v[8]),
                        posterior=float(v[14]),band=float(v[20]),e=float(err[j]),d=float(den[j]),
                        ref=float(ref[j])))
    table(root/f"cost{i}.csv",out)
    print("end",i,flush=True)


if __name__=="__main__":
    dest,i,home=sys.argv[1:]
    run(Path(home),Path(dest),int(i))
