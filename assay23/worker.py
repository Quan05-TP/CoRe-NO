"""A replayable one-thread worker. Deployment labels remain unavailable."""
import sys,time,os,math,gc,json
from pathlib import Path
import numpy as np
import torch
from observatory.h15.source import norm,rms
from . import recipe as R
from .recipe import C,L,F,B,D,O,T,transport


def score_features(x,p):
    # All confidence features computed from the 75 measurements and
    # their own 16 predicted outputs. No law label or deployment batch
    # normalization. Use homogeneous units.
    z,s=norm(x)
    a=p/s
    speed=rms(z[:,:8]-z[:,8:16])
    amp=rms(a)
    level=a.mean(1,keepdim=True)
    d=rms(a-level)
    magnitude=torch.cat((speed,amp,d,level.abs(),amp/(speed+.003),
                level.abs()/(amp+.0001),d/(amp+.0001)),1)
    maps=torch.cat([magnitude,(magnitude+.001).log(),level,
          level/(amp+.0001),z.abs().amax(1,keepdim=True),z.square().square().mean(1,keepdim=True),
          z[:,:8].mean(1,keepdim=True),z[:,8:16].mean(1,keepdim=True),z[:,:16]],1)
    return torch.cat((maps,maps[:,:14].clamp(-12.,12.)**2),1).double()


def calibrate(train,y,p,q,guess):
    # Fit sign and relative utility of a particular nonzero prediction
    # using independent simulation rows. Clip both outputs to feasible ranges.
    f=score_features(train,p)
    g=score_features(q,guess)
    mu=f.mean(0,keepdim=True)
    sd=f.std(0,unbiased=False,keepdim=True).clamp_min(.005)
    def feature(a):
        z=((a-mu)/sd).clamp(-6.,6.)
        return torch.cat((z,z[:,:12]*z[:,12:24],z[:,:1]*0.+1.),1)
    v=feature(f)
    loss=T.exact(y-p)
    ref=T.exact(y)
    win=(ref>loss).double()
    gain=((ref-loss)/T.exact(p).clamp_min(1.e-10)).clamp(-1.,1.).double()
    goal=torch.cat([win,gain],1)
    penalty=torch.eye(v.shape[1],device=v.device,dtype=v.dtype)*(.28*len(v))
    penalty[-1,-1]=0.
    A=torch.linalg.solve(v.T@v+penalty,v.T@goal)
    inference=feature(g)@A
    return torch.cat((inference[:,:1].clamp(0.,1.),inference[:,1:].clamp(-1.,1.)),1).float()


@torch.no_grad()
def eval_m(m,x,batch=96):
    z,s=norm(x)
    return F.evaluate(m,z,batch)*s


@torch.no_grad()
def extra(arm,m,x):
    z,s=norm(x)
    out={}
    if arm in R.DENSE:
        out["fields"]=torch.cat([m.read(u) for u in z.split(96)])*s
    if "judgement"in R.expected(arm):
        read=m.certify if isinstance(m,D.Dual)else m.estimate
        cert=torch.cat([read(u)[1] for u in z.split(96)])
        out["judgement"]=torch.cat([cert[:,:cert.shape[1]//2],cert[:,cert.shape[1]//2:].sigmoid()],1)
    if arm in R.Z.RULES:
        f,mass,v,act=map(torch.cat,zip(*[m.decide(u)[2:6]for u in z.split(96)]))
        out["local"]=f*s
        out["full"]=v*s
        out["weights"]=mass
        out["decision"]=act
    if arm in R.X.RULES:
        raw,mass=map(torch.cat,zip(*[m.estimate(u)[2:]for u in z.split(96)]))
        out["local"]=raw*s
        out["weights"]=mass
    if isinstance(m,transport.Receiver):
        prefix,step=map(torch.cat,zip(*[m.actions(u)[:2]for u in z.split(96)]))
        out["counter"]=torch.stack((prefix[:,m.central]*s,(prefix-step)[:,m.central]*s),1)
    return out


def execute(arm,mode,seed,d,x,special=None):
    gc.collect()
    if not seed:
        t=time.process_time()
        clock=time.perf_counter()
        F.seedall(826879+37*R.JOBS.index(arm))
        with torch.no_grad():
            answers=C.H.methods(mode,d,x,arm)
        return dict(arm=arm,mode=mode,seed=0,seconds=time.process_time()-t,elapsed=time.perf_counter()-clock),answers
    m,fixed,r=L.fit(arm,mode,d,seed,**({} if special is None else special))
    start=time.process_time()
    clock=time.perf_counter()
    timed=eval_m(m,x)
    r["deploy"]=time.process_time()-start
    q=time.process_time()
    # This secondary screen is charged separately and never selects
    # the unmodified reader. Consequences of its decisions are reported.
    u,y=[torch.cat(t)for t in zip(*d["cal"])]
    p=eval_m(m,u)
    valid=calibrate(u,y,p,x,timed)
    r["calibration"]=time.process_time()-q
    extras=extra(arm,m,x)
    m.load_state_dict(fixed)
    point=eval_m(m,x)
    r["additional"]=time.process_time()-q-r["calibration"]
    r["forecast_elapsed"]=time.perf_counter()-clock
    return r,dict(timed=timed,fixed=point,valid=valid,**extras)


def schedule(jobs,worker,total):
    if worker not in range(total)or total not in (1,2,4,8):raise ValueError("slots")
    # One seed stays on the same CPU process for all opponents.
    for i,(arm,mode,seed)in enumerate(jobs):
        if seed:
            slot=R.SEEDS.index(seed)%total
        else:
            # Deterministic interleaving across the two legal views.
            slot=i%total
        if slot==worker:yield arm,mode,seed


def run(root,sim,pack,folder,pin,worker,total):
    L.setup()
    a=root/"inventory.json"
    if R.sha(a)!=pin or R.doc(a)!=R.inventory(sim,pack,folder):raise ValueError("drift")
    u=R.data_inputs(folder)
    jobs=list(schedule(R.plan(),worker,total))
    hold=None
    for i,(arm,mode,seed)in enumerate(jobs):
        if R.completed(root,pin,arm,mode,seed):continue
        if hold!=mode:
            d=None
            gc.collect()
            d=L.common(sim,pack,mode)
            hold=mode
            x=R.layout(u,mode)
        if x.shape!=(R.N,75):raise ValueError("measurements")
        print("begin",i+1,len(jobs),worker,arm,mode,seed,time.strftime("%H%M%S"),flush=True)
        r,answers=execute(arm,mode,seed,d,x)
        r.update(slot=worker,slots=total)
        R.result(root,pin,r,answers)
        print("done",i+1,len(jobs),worker,arm,mode,seed,r.get("step"),r.get("chosen"),
            round(r["seconds"],2),round(r["elapsed"],2),time.strftime("%H%M%S"),flush=True)
        del answers,r
        gc.collect()


def probe(sim,pack,mode,arms,n):
    L.setup()
    d=L.common(sim,pack,mode)
    x=torch.cat([q[:60]for q,t in d['cal']])[:R.N]
    for arm in arms:
        seed=0 if arm in R.JOBS else 374787
        r,result=execute(arm,mode,seed,d,x,dict(cap=600.,fixed=n,limit=n,smoke=True))
        R.verify_arrays(arm,{k:np.asarray(a)for k,a in result.items()})
        if seed:
            np.testing.assert_array_equal(result["timed"].numpy(),result["fixed"].numpy())
        print(mode,arm,"shapes OK",round(r["seconds"],3),flush=True)


if __name__=="__main__":
    job=sys.argv[1]
    if job=="start":
        L.setup()
        print(R.prepare(*map(Path,sys.argv[2:6])))
    elif job=="worker":
        run(*map(Path,sys.argv[2:6]),sys.argv[6],*map(int,sys.argv[7:9]))
    elif job=="seal":print(R.seal(Path(sys.argv[2]),sys.argv[3]))
    elif job=="probe":
        keys=L.NEURAL if sys.argv[5]=="all"else sys.argv[5].split(",")
        probe(Path(sys.argv[2]),Path(sys.argv[3]),sys.argv[4],keys,int(sys.argv[6]))
    else:raise ValueError(job)
