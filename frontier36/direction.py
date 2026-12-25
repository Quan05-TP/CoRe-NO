"""Change temporal phase after fitting, at exactly the same measurements."""
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from relay35 import replay,source,study,history
from resolve31 import propagation as P
from aperture32 import gaussian as G
from . import flight as V

@torch.no_grad()
def frozen(args,c30,dest,models=("Flight","FlightReverse"),seed=3509681):
    torch.set_num_threads(1)
    cases=list(replay.released(args,c30))
    x=np.concatenate([a for k,a,y in cases])
    ptr=np.cumsum([0]+[len(a)for k,a,y in cases])
    t=source.D.I.CORE
    rows=[]
    with threadpool_limits(1):
        for k in models:
            for clock,m in replay.load(args[0]/"flight",k,seed):
                H=m.kernel()[0]
                for change,flip,lag in (("intact",False,0.),("flip",True,0.),
                        ("delay",False,.5),("advance",False,-.5)):
                    m.frozen_flip=flip
                    m.frozen_delay=lag
                    torch.testing.assert_close(m.kernel()[0],H,atol=0.,rtol=0.)
                    p=study.S.read(m,x,device="cpu")
                    if change=="intact":ref=p
                    for j,(name,h,y)in enumerate(cases):
                        z=slice(ptr[j],ptr[j+1])
                        depth=P.report(P.measured(P.feature(y),p[z]).mean(0)[-1])
                        stats=G.stats(y[:,t],p[z][:,t])
                        rows.append(dict(model=k,budget=clock,panel=name,change=change,
                            skill=stats["skill"],deep=depth["skill"],angle=depth["relative"],
                            shift=(G.rms(ref[z][:,t]-p[z][:,t])).mean()/G.rms(y[:,t]).mean()))
                    if clock=="fixed":print(k,change,*[round(r["skill"],1)for r in rows[-15:]],flush=True)
    G.save(dest,rows)


def results(args,c30,models=V.PILOT):
    from pathlib import Path
    from . import reveal
    dest=Path("relay35/development/flight")
    history.compile_models(args,args[0]/"flight",dest,models,expanded=True)
    replay.compare(args[0],c30,[("flight",k)for k in models],dest/"replay30.csv")
    frozen(args,c30,dest/"direction.csv",models)
    reveal.run(args,c30,dest/"reveal.csv",models)
