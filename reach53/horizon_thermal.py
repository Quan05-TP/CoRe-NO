"""Produce held controlled runs on the same mesh and under the same checks as CUT."""
from pathlib import Path
import sys
import numpy as np
import torch
from .layer import Layer,start,parameters,REFINE,compare,TICKS,SCALES,ENDS
from .horizon_data import SAMPLES,extract,save,exists,merge
from .archive import sha,put
from .evaluate import await_fit
from .budget import configure


class Controlled(Layer):
    def __init__(self,n,cases,device,samples=SAMPLES,offset=(13579111,1867)):
        self.offset=offset
        super().__init__(n,cases,device)
        def scale(ra,pr,*_):return np.array([np.sqrt(pr/ra),1./np.sqrt(pr*ra)])
        ratio=np.stack([scale(*samples[i])/scale(*parameters(i))for i in cases])
        self.diff=self.diff*self.torch(ratio)[:,:,None,None]
        self.stiffness=(self.diff*self.mask).amax((1,2,3))*self.dt
        assert (self.stiffness<2.78).all()

    def initial(self):
        x=np.stack([start(self.n,self.offset[0]+self.offset[1]*i) for i in self.cases])
        return self.project(torch.fft.rfft2(self.torch(np.stack([np.zeros_like(x),x],1))))


@torch.no_grad()
def compute(n,cases,device,samples=SAMPLES,offset=(13579111,1867)):
    a=Controlled(n,cases,device,samples,offset)
    z=a.initial()
    hist=[]
    for j in range(max(TICKS)+1):
        if j in TICKS:hist.append(a.diagnostics(z))
        if j<max(TICKS):
            for _ in range(10*n//96):z=a.step(z)
    data,wall,tail=[torch.stack(x,1).cpu().numpy()for x in zip(*hist)]
    result={}
    for j,i in enumerate(cases):
        ra,pr,_=samples[i]
        cfl=float(a.peak[j]*a.dt*n/2.)
        u=data[j]
        assert u.shape==(len(TICKS),96,49)and np.isfinite(u).all()
        assert wall[j].max()<1.e-9 and np.isfinite(tail[j]).all()and cfl<1.
        result[i]=u,dict(case=i,seed=offset[0]+offset[1]*i,ra=ra,pr=pr,size=n,dt=a.dt,
                        max_boundary=float(wall[j].max()),peak_cfl=cfl,diffusion=float(a.stiffness[j]),
                        max_tail=float(tail[j].max()),block=sha(u.tobytes()),initial=sha(u[0].tobytes()))
    return result


def blocks(x):
    centers=[(u,v)for u in (12,36,60,84)for v in (20,28)]
    for h in SCALES:
        for t in ENDS:
            ix=[TICKS.index(t+h*j)for j in range(-4,1)]
            yield extract(x[ix],np.arange(5)*h*.05,centers,1,h,True)


def run(root,slot,prev,samples=SAMPLES,offset=(13579111,1867)):
    configure()
    assert slot in range(8)and torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    await_fit(prev/f"lane{slot}.log",slot,timeout=54000)
    torch.cuda.set_per_process_memory_fraction(.44)
    cases=list(range(6*slot,6*slot+6))
    todo=[k for k in cases if not exists(root,"Rolls",k)]
    for k in REFINE:
        if k in cases and k not in todo and not(root/f"refine{k}.json").exists():todo.append(k)
    if todo:
        coarse=compute(96,todo,"cuda",samples,offset)
        for k,(u,m)in coarse.items():
            save(root,"Rolls",k,k//2,m,merge(blocks(u)))
        q=[k for k in todo if k in REFINE]
        if q:
            for k,(v,f)in compute(192,q,"cuda",samples,offset).items():
                put(root/f"refine{k}.json",dict(fine=f,check=compare(coarse[k][0],v)))
                print("mesh",k,flush=True)
    print("end",slot,flush=True)


if __name__=="__main__":run(Path(sys.argv[1]),int(sys.argv[2]),Path(sys.argv[3]))
