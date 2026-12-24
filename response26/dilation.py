"""A clock-stress test in development only. No examples enter training.

Start from one warm simulated state. Save short histories at multiple
solver intervals using the same frame indices, using the actual stepper.
Do not create labels by rescaling a single discrete-time target.
"""
import torch
from pathlib import Path
import numpy as np
from continuum25 import quartet as Q,intake as I
RATIOS=(1.,.25,.0625,.015625,.00390625,.0009765625)
START=8195338241


def run(j,n,device):
    # Warm up without an intervention. 1 unit is a native reporting
    # interval of this simulator, not a time in a foreign archive.
    sim=Q.Fluid(START+j,n,80,48,32,device)
    step=Q.stepper(sim,32)
    for _ in range(28+(j%4)*6):
        step()
    index=torch.as_tensor(I.sites(),device=device)
    i,k,t=index.T.long()
    result=[]
    q=sim.q.clone()
    dt=sim.step
    coeff=sim.coeff.clone()
    # All histories start with the same state. Endpoints in physical
    # time move with the reporting rate, but t=0 is always index 12.
    for ratio in RATIOS:
        sim.q.copy_(q)
        ticks=max(1,round(32*ratio))
        scale=32*ratio/ticks
        sim.step=dt*scale
        sim.coeff.copy_(coeff.double().pow(scale).float())
        advance=Q.stepper(sim,ticks)
        states=[sim.frame()]
        for _ in range(14):
            advance()
            states.append(sim.frame())
        u=torch.stack(states,1)
        x=u[:,12+t,i,k]
        y=torch.diff(u[:,-5:,8:12,5:15],dim=1).flatten(1)
        assert torch.isfinite(x).all() and torch.isfinite(y).all()
        result.append(torch.cat((x,y),1).cpu().numpy())
    return np.stack(result)


def simulate(f,n=16,chunks=12,device="cuda"):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    a=[]
    for j in range(chunks):
        a.append(run(j,n,device))
        print(j, np.sqrt(np.mean(a[-1][:,:,-160:][:,:,I.CORE]**2,(1,2))),flush=True)
    z=np.ascontiguousarray(np.concatenate(a,1))
    assert z.shape==(len(RATIOS),n*chunks,973)
    print("clock stress development",I.tag(z),z.shape,flush=True)
    f.parent.mkdir(parents=True,exist_ok=True)
    with f.open("xb") as h:
        np.savez(h,rows=z,digest=I.tag(z),ratios=RATIOS,seed=START)
    return z
