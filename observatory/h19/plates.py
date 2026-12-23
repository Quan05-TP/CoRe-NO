"""Forced or autonomous periodic thermal episodes at two adjacent origins."""
import sys,math,time
from pathlib import Path
import numpy as np
import torch
from ..h17 import cavity
from ..h18 import warming,slices
from . import pairs

BASE=19351000
NSTEPS=48
BATCH=256

def schema(slot,i):
    return ("forced","forced","slow","broad")[(slot+i//8)%4]

def settings(slot,i):
    key=schema(slot,i)
    if key=="broad":return slices.config(slot,i)
    if key=="slow":
        dt=(.15,.25,.38,.45,.53,.56,.66,.82,1.15,1.23,1.35,1.48)[(slot+7*i)%12]
        return 64,24,2*math.pi,1,31+(slot*7+i*11)%35,max(1,round(dt*24))
    # Keep the first queried frame near the onset of an instability.
    return 80,30,4.,0,10+(slot*7+i*3)%12,30+(slot*3+i)%5-2

def episode(box,seed,half,steps,warm,gap,step):
    if isinstance(box,warming.Forced):box.boundary(box.clock)
    frame=warming.frame(box,seed,half,"cuda")
    for _ in range(steps*warm):step()
    frames={}
    for k in range(12,-4,-1):
        if k in pairs.REQUIRED:frames[k]=frame()
        if k!=-3:
            for _ in range(gap):step()
    return pairs.pair(frames)

def stationary(slot,i):
    return schema(slot,i)=="forced" and (slot//4+i)%2==0

def simulate(root,slot,count=NSTEPS,bs=BATCH,mix=False):
    dest=root/"rolls"
    dest.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    t=time.monotonic()
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        init=None
        for i in range(count):
            f=dest/f"s{slot:02d}.{i:04d}.npz"
            if (mix and stationary(slot,i))or f.exists():continue
            seed=BASE+8*i+slot
            key=schema(slot,i)
            n,steps,aspect,half,warm,gap=settings(slot,i)
            raw=warming.model(key,n,steps,aspect,bs,seed)
            if init!=(key,n,steps,aspect,half):
                init=(key,n,steps,aspect,half)
                box=raw
                clean=warming.model(key,n,steps,aspect,bs,seed)
                warming.advance(box)
                warming.advance(box)
                q=box.state.clone()
                warming.reset(box,clean)
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph,stream=stream):
                    warming.advance(box)
                graph.replay()
                graph.replay()
                torch.testing.assert_close(box.state,q,atol=.0002,rtol=.003)
                # Restore the original before the real burn-in.
                raw=clean
            warming.reset(box,raw)
            out=episode(box,seed,half,steps,warm,gap,graph.replay)
            w=box.wall_error()
            if w>.0002 or not torch.isfinite(box.state).all()or box.frame(box.state).abs().max()>10:
                raise ValueError(("unstable",seed,w))
            params=warming.params(raw,key).repeat_interleave(2,0).cpu().numpy()
            cavity.save(out,f,n=n,seed=seed,wall=w,cadence=gap/steps,params=params,half=half,schema=key)
            if i%4==0 or i==count-1:
                print(slot,i,seed,n,round(time.monotonic()-t,1),float(out["y"].std()),flush=True)
    if mix:
        from . import pulse
        pulse.simulate(root,slot,count,bs,"rolls",True,stationary)
    print("ROLLS COMPLETE",slot,flush=True)
if __name__=="__main__":simulate(Path(sys.argv[1]),*map(int,sys.argv[2:]),mix=True)
