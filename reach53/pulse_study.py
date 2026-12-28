"""Test whether different broadcast directions predict different informative sites.

The conditional covariance mechanism is compared with direct payoff
regression. Both learn only from virtual traces and central changes.
Selector scores are functions of the common measurements alone.
"""
from pathlib import Path
import numpy as np
import torch
from .pulses import generate,pairs,observe,PRIORITIES,certificate
from .geometry import ACTIVE
from .learn import loss,Innovation,predictions,fixed_actions
from .budget import configure,fit,report,digest,purge
from .source import SEEDS
from .decision import Design
import random
import time
import sys

SETTINGS={
    "fitting":((.42,.62,.82,1.02,1.22),(.22,.62),48,36),
    "fixed":((.51,.91),(.22,.62),18,10),
    "unseen":((.54,.97,1.29),(.3,.73),24,15),
    "wider":((.68,1.19),(.56,1.02),14,10)
}


def block(l,loc,h,p,rng,mode,noise):
    o,y=observe(h,p,mode,noise,int(rng.integers(100000000)))
    o,y=o.reshape(-1,3,33),y.reshape(-1,1,16)
    code=ACTIVE.index(l)
    n=len(o)
    # A constant clock cannot indicate velocity or pulse identity.
    a=np.column_stack([o.reshape(n,-1),y.reshape(n,16),np.full(n,code)]).astype('f')
    assert a.shape==(n,116)and np.isfinite(a).all()
    return a,np.repeat(loc,4,axis=0)


def emit(stage,seed):
    speeds,w,n,repeats=SETTINGS[stage]
    rng=np.random.default_rng(seed)
    rows={}
    for l in ACTIVE:
        # Positivity failure under joint support, observed during construction.
        # The wider-pulse diagnostic is conditional on gaps 8 and 14 only.
        if stage=="wider" and l.gap==4:continue
        for speed in speeds:
            q=generate(l,speed,n,rng,width=w)
            loc,h,p,_=pairs(l,q,rng,repeats)
            if stage!="fitting":certificate(l,loc,h,p)
            modes=[("pilot",0.)]
            if stage=="unseen":
                modes+=[("none",0.),("shuffled",0.),("pilot",.005),("pilot",.025)]
            for mode,noise in modes:
                k=mode+str(noise) if mode=="pilot" else mode
                rows.setdefault(stage+"_"+k,[]).append(block(l,loc,h,p,rng,mode,noise))
    for tag,blocks in rows.items():
        yield tag,tuple(np.concatenate(v)for v in zip(*blocks))


def packets(a,device="cuda"):
    a=torch.as_tensor(a,device=device)
    o=a[:,:99].reshape(-1,3,33)
    q=torch.cat([o[:,:,:23].flatten(1),a[:,115:116],torch.ones_like(a[:,115:116])],1)
    from .innovation import labels
    z,y=labels(o,a[:,99:115,None].transpose(1,2),q)
    return torch.cat([q,z,y],1)


def train_data(seed,stage,device="cuda"):
    tag,(a,_)=next(emit(stage,seed))
    return packets(a,device)


def scenarios(seed,device):
    for stage in ("unseen","wider"):
        for tag,(a,k)in emit(stage,seed):
            x=packets(a,device)
            loc=torch.as_tensor(k,device=device)
            assert torch.equal(x[::4,:71],x[3::4,:71])
            assert torch.equal(loc[::4],loc[3::4])
            yield tag,x,loc


@torch.no_grad()
def design_controls(design,x):
    parts=[]
    for packet in x[::4,:71].split(256):
        _,_,s,d=design(packet)
        parts.append(torch.stack((s.argmax(1),d.argmax(1)),1))
    a=torch.cat(parts).repeat_interleave(4,dim=0)
    return {"Law":a[:,0],"LawVariance":a[:,1]}


@torch.no_grad()
def diagnose(net,x,loc,fixed,ids):
    q=x[:,:71]
    value,var,before,actual,denom,risk=predictions(net,x)
    chosen=value.argmax(1)
    # Every sign in a matched ambiguity class must choose the same action.
    assert torch.equal(chosen.view(-1,4),chosen[::4,None].expand(-1,4))
    pairs=torch.as_tensor(PRIORITIES,device=x.device)
    hits=(loc[:,None,None,:]==pairs[None,:,:,None]).any(2).sum(2)
    info=hits.argmax(-1)
    picks={"Adaptive":chosen,"Fixed":fixed.index_select(0,x[:,69].long()),
           "Variance":var.argmax(1),"Original":chosen*0,"Informed":info,**ids}
    out={}
    for k,v in picks.items():
        l=actual.gather(1,v[:,None]).double()
        count=hits.gather(1,v[:,None]).float()
        out[k]=[float(l.sum()),float(count.mean()),float((count==2.).float().mean())]
    out["Uniform"]=[float(actual.double().sum()/45.),float(hits.float().mean()),1./45.]
    out["Privileged"]=[float(actual.min(-1).values.double().sum()),None,None]
    return dict(policies=out,count=len(x),denom=float(denom.double().sum()),
                before=float(before.double().sum()))


def trial(dest,slot,previous):
    configure()
    assert torch.cuda.device_count()==1 and "A800" in torch.cuda.get_device_name()
    for _ in range(6400):
        text=(previous/f"lane{slot}.log").read_text()
        if "end "+str(slot)in text or "Traceback ("in text:break
        time.sleep(2.)
    else:raise TimeoutError(slot)
    seed=SEEDS[slot]-80000
    print("templates",slot,flush=True)
    train=train_data(131024,"fitting")
    fixed=train_data(212183,"fixed")
    design=Design().cuda()
    tests={n:(x,t,design_controls(design,x))for n,x,t in scenarios(314228,"cuda")}
    agenda=["Innovation","Factor","UpdateOnly","JointFree","NoMoments"]
    random.Random(11345+slot).shuffle(agenda)
    for k in agenda:
        path=dest/f"{k}{slot}.json"
        if path.exists():continue
        purge()
        print("begin",slot,k,flush=True)
        net,stats,states=fit(k,train,seed,limit=70.,steps=16384,
                             factory=Innovation,loss_fn=loss)
        res={}
        for tag in ("fixed","time"):
            net.load_state_dict(states[tag])
            actions=fixed_actions(net,fixed)
            res[tag]={n:diagnose(net,x,t,actions,ctrl)for n,(x,t,ctrl)in tests.items()}
        report(path,dict(stats=stats,results=res,bank=digest(train)))
        print("done",slot,k,flush=True)
        del net,states
    print("end",slot,flush=True)


if __name__=="__main__":
    trial(Path(sys.argv[1]),int(sys.argv[2]),Path(sys.argv[3]))
