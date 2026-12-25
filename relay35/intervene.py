"""Perturb the exterior motion calculation without refitting a reader."""
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from aperture32 import gaussian as G
from resolve31 import propagation as P
from . import source as S,study


@torch.no_grad()
def run(args,folder,dest,seed,models):
    torch.set_num_threads(1)
    out=[]
    with threadpool_limits(1):
        test=list(S.released(args[2]))
        u=np.vstack([x for _,(x,_),_ in test])
        for name in models:
            path=folder/(name+"_"+str(seed))
            z=torch.load(path.with_suffix(".pt"),map_location="cpu",weights_only=False)
            net=study.create(name,None)[0].eval()
            for clock,state in z["states"].items():
                net.load_state_dict(state,strict=True)
                for tag in (name,"NoJet","Disorder","WrongJet","NoVector","NoMetric","JetTime"):
                    # These cases change only the feature map. The learned
                    # weights, encoder, physics cues, unit and input stay fixed.
                    net.kind=tag
                    response=study.S.read(net,u,device="cpu")
                    if tag==name:baseline=response.copy()
                    start=0
                    for key,(x,y),g in test:
                        t=slice(start,start+len(x))
                        start+=len(x)
                        fields=response[t]
                        c=S.D.I.CORE
                        stats=G.stats(y[:,c],fields[:,c])
                        rel=P.report(P.measured(P.feature(y),fields).mean(0)[-1])
                        out.append(dict(model=name,seed=seed,clock=clock,panel=key,
                            intervention="Original"if tag==name else tag,
                            change=G.rms((fields-baseline[t])[:,c]).mean()/stats["baseline"],
                            relative=rel["relative"],quadrature=rel["quadrature"],**stats))
                    assert start==len(u)
    G.save(dest,out)
    print("interventions",len(out),flush=True)
