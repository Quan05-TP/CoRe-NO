"""Generate paired roll observations at unknown aspect, phase and cadence.

A 2D ensemble for transfer. No 3D fields, held forcing histories or
parameters from a query enter this routine. The underlying equation has
two heated plates with horizontal periodicity. Observe either the full
period or a translate of one half-period with unobserved side traces.
"""
import sys,math,time
import numpy as np
import torch
from pathlib import Path
from ..h15 import rolls
from ..h17 import cavity
from . import sequence,warming

BASE=18150400
NSTEPS=32
BATCH=256
def config(slot,i):
    n,stride,aspect,half=[(64,24,math.pi,0),(80,30,2.,0),(96,36,math.pi,1),
                          (112,40,4.,1)][(slot+i//8)%4]
    interval=(.04,.065,.085,.115,.16,.21,.30,.52,.78,1.,1.18,1.32)[(slot*3+i*5)%12]
    warm=19+(slot*11+i*23)%25
    return n,stride,aspect,half,warm,max(1,round(interval*stride))

def origin(box,seed,half,device):
    gen=torch.Generator(device=device).manual_seed(seed+312)
    n=box.n
    m=n//(1+int(half))
    w=rolls.weights(m,device)
    ids=torch.randint(n,(box.batch,1),generator=gen,device=device)
    ix=(torch.arange(m,device=device)+ids)%n
    def frame():
        u=torch.fft.irfft2(box.state[:,1].contiguous())
        v=.5*(u[:,:,:n//2]+u[:,:,1:n//2+1])+1.-box.z
        view=v.gather(1,ix[:,:,None].expand(-1,-1,n//2))
        return (w@view)@box.wz.T
    return frame

def episode(step,frame,burn,stride):
    for _ in range(burn):step()
    frames={}
    for k in range(24,-4,-1):
        if k in sequence.REQUIRED:frames[k]=frame()
        if k!=-3:
            for _ in range(stride):step()
    return sequence.pair(frames)


def simulate(root,slot,count=NSTEPS,bs=BATCH):
    dest=root/"slices"
    dest.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    t=time.monotonic()
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        init=None
        for i in range(count):
            f=dest/f"s{slot:02d}.{i:04d}.npz"
            if f.exists():continue
            seed=BASE+8*i+slot
            key=warming.schema(slot,i)
            n,steps,aspect,half,warm,gap=warming.settings(slot,i)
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
            out=warming.gen(box,seed,half,steps,warm,gap,graph.replay,"cuda")
            w=box.wall_error()
            if w>.0002 or not torch.isfinite(box.state).all()or box.frame(box.state).abs().max()>10:
                raise ValueError(("unstable",seed,w))
            params=warming.params(raw,key).repeat_interleave(2,0).cpu().numpy()
            cavity.save(out,f,n=n,seed=seed,wall=w,cadence=gap/steps,params=params,half=half,schema=key)
            if i%4==0 or i==count-1:
                print(slot,i,seed,n,round(time.monotonic()-t,1),float(out["y"].std()),flush=True)
    print("SLICES COMPLETE",slot,flush=True)
if __name__=="__main__":simulate(Path(sys.argv[1]),*map(int,sys.argv[2:]))
