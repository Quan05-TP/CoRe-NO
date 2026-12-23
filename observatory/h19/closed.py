"""Fresh bounded two-dimensional convection trajectories."""
import sys,time
import torch
from pathlib import Path
from ..h17 import cavity
from . import plumes
BASE=19391000
NSTEPS=32
BATCH=256

class Reader:
    def __init__(self,box):self.box=box
    def view(self):return self.box.frame(self.box.state)

def simulate(root,slot,count=32,bs=256):
    dest=root/"closed"
    dest.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    t=time.monotonic()
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        grid=None
        for i in range(count):
            f=dest/f"s{slot:02d}.{i:04d}.npz"
            if f.exists():continue
            seed=19391000+8*i+slot
            c=cavity.config(slot,i)
            n,stride,strength=c
            if c!=grid:
                grid=c
                box=cavity.Domain(n,bs,dt=.5/stride,strength=strength)
                box.reset(seed)
                q=box.state.clone()
                for _ in range(4):q=box.step(q)
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph,stream=stream):
                    box.state.copy_(box.step(box.step(box.state)))
                graph.replay()
                graph.replay()
                torch.testing.assert_close(box.state,q,atol=.0002,rtol=.003)
            box.reset(seed)
            cadence=(.5,.75,.875,1.,1.,1.,1.125,1.25)[(i*3+slot)%8]
            burn=round(stride*(8.+(slot*13+i*7)%26))
            duration=round(stride*cadence)
            data=plumes.episode(Reader(box),graph.replay,burn,duration)
            wall=box.wall_error()
            if wall>.0002 or box.frame(box.state).abs().max()>3.:raise ValueError((seed,wall))
            cavity.save(data,f,params=box.truth.repeat_interleave(2,0).cpu().numpy(),seed=seed,n=n,wall=wall,
                 dt=box.dt,cadence=duration/stride,burn=burn/stride)
            if i%3==0 or i==count-1:
                print(slot,i,seed,n,round(time.monotonic()-t,2),wall,
                      round(float(data["y"].std()),5),flush=True)
    print("CLOSED COMPLETE",slot,flush=True)

if __name__=="__main__":simulate(Path(sys.argv[1]),*map(int,sys.argv[2:]))
