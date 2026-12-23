"""Refinement crosscheck using the same physical draw and observation clock."""
from pathlib import Path
import sys,math
import numpy as np
import torch
from . import wave,plumes
from ..h15.ranges import write
from ..h15.rolls import weights

def rms(z):return z.flatten(1).square().mean(1).sqrt()


def report(a,b):
    x=a[:,-1]-a[:,-2]
    y=b[:,-1]-b[:,-2]
    def sub(d):
        z=d[:,3:7,3:7]
        return z
    scores={}
    for label,s,t in (("all",x,y),("center",sub(x),sub(y))):
        scores[label]=dict(raw=float(rms(s-t).mean()),relative=float(rms(s-t).mean()/rms(t).mean()),
                           level=float(rms(t).mean()))
    scores["signal"]=float(rms(a-b).mean()/rms(b).mean())
    return scores


def slab(n,dt,batch):
    a=plumes.Slab(n,2*math.pi,dt)
    a.start(batch,1752711+n)
    graph=plumes.graph_for(a,torch.cuda.current_stream())
    views=[]
    for i in range(24*round(1/dt)+1):
        if i>=18*round(1/dt)and i%round(1/dt)==0:views.append(a.view())
        if i<24*round(1/dt):graph.replay()
    return torch.stack(views,1)[:,:,5:15,5:15],a.residuals()


def acoustic(kind,mult,batch):
    n=128
    a,v,_=wave.start(n,batch,3526614,kind)
    # Use the same fine-grid field for both solutions. Only vary the time integration.
    iters=20 if kind=="strata"else 15
    step,count=wave.solver(a,v,1.,True,refinement=mult)
    W=weights(n,"cuda")
    views=[]
    for k in range(1,iters+1):
        for i in range(count):a=step()
        if k>iters-7:views.append((W@a@W.T)[:,5:15,5:15])
    return torch.stack(views,1),count


def check():
    d={}
    for kind in wave.BASE:
        a,m=acoustic(kind,1,128)
        b,n=acoustic(kind,3,128)
        d[kind]=dict(steps=[m,n],count=len(a),change=report(a,b))
        print(kind,d[kind],flush=True)
    for n in (24,28,32,40):
        dt=plumes.config((24,28,32,40).index(n),0)[2]
        a,r=slab(n,dt,8)
        b,t=slab(n,dt/2,8)
        d[str(n)]=dict(dt=dt,episodes=8,views=len(a),coarse=r,fine=t,change=report(a,b))
        print(n,d[str(n)]["change"],flush=True)
    return d
if __name__=="__main__":
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    with torch.cuda.stream(torch.cuda.Stream()):write(Path(sys.argv[1]),check())
