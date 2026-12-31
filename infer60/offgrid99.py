"""Development stress test on unknown spatial periods and elapsed times.

Only the generator and the evaluator see the period, clock or law.
All predictions are formed inside the anonymous infer function. Compares
two banks with equal candidate counts with fixed and free phase scale. The anchors deliberately
omit the simulator's usual 160. None is on the design grid in this probe.
"""
from pathlib import Path
import sys,time
import numpy as np
import torch
from . import scale99 as w,movie94 as m,state94 as s,double97 as a
from . import paired90 as p, layout74 as g, reconcile98 as rec, generator81 as gen
from .design80 import rms,ctr
from .registry import ar,save,table
from reach53.budget import configure,clock

FAMILIES=("Advect","Disperse","Attenuate","Exchange","TwinLine","TwinPlate","TwinRadial","Mixed")
ACTUAL=(137.3,149.65,160.,165.84,178.78,191.05)
REPS=4
GAPS=(14,4)
SEED=9976711


def draw(seed,law,gap,length,width):
    k,scale,wave,loss,vel,speed,c,att,rng=p.draw(seed,gap,law if law in p.MODES else "Exchange",width,None)
    k=k*(p.L/length)
    r=np.linalg.norm(k,axis=1)
    omega=k@vel*speed
    delay=int(rng.integers(27,100))
    coords=np.vstack((g.past(gap)[0],g.array(gap)[0]+[0,0,delay],g.TARGET+[0,0,delay]))
    if law=="Disperse":omega*=r*r/.28
    if law in ("Exchange","TwinRadial"):omega=c*r
    if law=="TwinPlate":omega=(.6+1.45*speed)*r*r
    if law=="Mixed":omega=omega*.7+speed*r*.34*np.cos((k[:,0]+k[:,1])*4.)
    if law=="TwinRadial":loss=.25*att+0.*r
    if law=="Attenuate":loss=att*r*r
    if law=="TwinPlate":loss=att*r*r
    def state(sign):
        return p.operator(coords,k,scale,omega,loss,sign)@rng.normal(size=2*len(k))
    y=state(1.)
    if law.startswith("Twin"):y=(y+state(-1.))*.70710678118
    return y[:4060],y[4060:4135],y[-16:]-y[-32:-16],delay


def infer(h,q,gap,dilated,anchors=w.ANCHORS,estimator=w.estimate):
    values=[]
    for pair in (False,True):
        for ell in anchors:
            if dilated:
                z,v,L=estimator(h,q,gap,ell,pair)
            else:
                z,v=(a.apply if pair else s.apply)(h,q,gap,ell)
                L=h.new_full((len(h),),ell)
            values.append((z,v,L))
    z,v,L=[torch.stack(x,2 if j<2 else 1)for j,x in enumerate(zip(*values))]
    # Compare the same non-supervised energy on both banks.
    fit,held,u,peak,mag=(v[...,k]for k in (3,4,8,14,10))
    cost=(.23*(fit+.000005).log()+.26*(held+.0004).log()+.51*(u+.00004).log()
             -.12*peak.log()+.50*(mag-1.75).clamp(0.,4.))
    prob=(-6.*cost).softmax(-1)
    pick=cost.argmin(-1)
    avg=(prob[...,None]*z[:,:,:,0]).sum(2)
    best=rec.top(v,pick)
    length=L.gather(1,pick)
    accept=(best[...,3]<.003)&(best[...,8]<.012)&(best[...,14]>.55)&(best[...,4]<.40)
    return avg,best,length,accept,rec.top(z[...,6,:],pick),pick


@torch.no_grad()
def run(root,i,home):
    configure()
    assert torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    t0=clock("cuda")
    law=FAMILIES[i]
    out=[]
    for gap in GAPS:
        for k,length in enumerate(ACTUAL):
            cases=[]
            for j,width in enumerate((4.8,8.,12.,16.)):
                seed=SEED+10000*i+50000*gap+100*k+j
                cases.append(draw(seed,law,gap,length,width))
            h,q,y,t=[torch.tensor(np.stack(x),device="cuda") for x in zip(*cases)]
            h,q=h.float(),q.float()[:,None]
            y=ctr(y)
            for flex in (False,True):
                start=clock("cuda")
                res=[infer(z,f,gap,flex)for z,f in zip(h.split(2),q.split(2))]
                duration=clock("cuda")-start
                pred,diag,L,keep,legacy,pick=map(torch.cat,zip(*res))
                err=rms(pred[:,0]-y)
                ref=rms(legacy[:,0]-y)
                den=rms(y)
                print("checked",law,gap,length,int(flex),round(float(err.sum()/den.sum()),4),
                      np.round(L[:,0].cpu().numpy(),2).tolist(),int(keep.sum()),round(duration,1),
                      round(clock("cuda")-t0,1),flush=True)
                for j in range(REPS):
                    v=diag[j,0]
                    out.append(dict(law=law,gap=gap,length=length,free=int(flex),sample=j,
                        n=REPS,seconds=duration/REPS,estimate=float(L[j,0]),delay=int(t[j]),
                        elapsed=int(v[6]),mode=int(v[-1]),chosen=int(pick[j,0]),keep=int(keep[j,0]),
                        residual=float(v[3]),validation=float(v[4]),packet=float(v[8]),
                        posterior=float(v[14]),band=float(v[20]),e=float(err[j]),d=float(den[j]),
                        ref=float(ref[j])))
    table(root/f"scores{i}.csv",out)
    print("end",i,flush=True)


if __name__=="__main__":
    dest,i,home=sys.argv[1:]
    run(Path(dest),int(i),Path(home))
