"""Locality and history tests on the open benchmark.

The planner information is limited to observations. The evaluator sees
the interior after the per-request prediction. An experiment for choosing
the honest operating point before the new public benchmark.
"""
from pathlib import Path
import time,sys,numpy as np,torch
from . import flow80 as f,sector80 as sec,opened80 as old,layout74 as l
from . import cov79 as cv,adapt74 as base
from .registry import table,ar
from .opened80 import norm,ctr

NAMES=("Past","Local","Current","Static","Anti","Offset","Moving","Mixture","Guard","Selected",
       "Replay","NoFlow","Screen","NoPast","Pure79","Now79","History79","AKR","Zero")


def limit(p,observed,multiple=1.25):
    maxsize=norm(ctr(observed))*multiple
    return p*(maxsize[:, :,None]/norm(p).clamp_min(1.e-30)).clamp_max(1.)[...,None]


def normalize(x):
    return x/x.sum(-1,True).clamp_min(1.e-60)


def respond(h,q,g,it):
    law=f.bank(g,h.device)
    m,d=f.getxy(h,g)
    x,y=l.gather(h,g)
    left=law.learn(f.leave(m),f.leave(d),it)
    samples=x[:,:,0].unflatten(1,(4,5))
    proxy=sec.evaluate(law,left,samples)
    local=[t.flatten(1,2)if j<3 else t for j,t in enumerate(proxy)]
    current=sec.evaluate(law,law.learn(m,d,it),q)
    held=local[0].flatten(-4,-2)
    out=current[0].flatten(-4,-2)
    old_signal=base.increments(x[:,:,0],g,0)
    now_signal=base.increments(q,g,0)
    b=cv.bank(g,h.device)
    hp=b.support(h)
    partial=(hp.sum(1,True)-hp)/3.
    past=b.predict(0,x[:,:,0],partial.repeat_interleave(5,1))
    now=b.predict(0,q,hp.mean(1,True))
    prior=ctr(base.akr(x[:,:,0],g,0))
    akr=ctr(base.akr(q,g,0))
    def blend(z,r,w,signal,kernel,ak):
        votes,shrunk,risk=sec.criteria(r)
        pn=limit(z,signal)
        scaled=limit(torch.cat((kernel,ak.unsqueeze(-2)),2),signal)
        cost=(risk+.04).log()
        extra=torch.cat((scaled,ak[:,:,None]*0.,limit(votes[:,:,None],signal),
                         limit(shrunk[:,:,None],signal)),2)
        return torch.cat((pn,extra),2),risk
    a,eral=blend(held,local,None,old_signal,past,prior)
    b,erq=blend(out,current,None,now_signal,now,akr)
    # 0..23 are transfer controls, 24..27 are CV79, 28 AKR, 29 zero.
    risk=norm(a-ctr(y)[:,:,None]).sum(1)/norm(ctr(y)).sum(1,True).clamp_min(1.e-45)
    g0=norm(ctr(now_signal))
    g1=norm(ctr(old_signal))
    u=torch.cat((erq,erq.new_ones((*erq.shape[:2],8))),2)
    v=torch.cat((eral,eral.new_ones((*eral.shape[:2],8))),2)
    stability=(u+.08)/(v.mean(1,True)+.08)
    w=(-20.*(risk[:,None]+.075).log()).expand(len(q),q.size(1),-1)
    keys=(0,1,3,9,12,13,15,21,24,26,27,28,29,30,31)
    def choose(logit,idx):
        return (b[:,:,idx,:]*logit[...,idx,None].softmax(-2)).sum(-2)
    voted=choose(w,keys)
    side=choose(w-6.*stability.log(),keys)
    test=choose(w-6.*stability.log(),(3,4,9,10,15,16,21,22,24,26,27,28,29))
    off=choose(w,(24,26,27,28,29))
    bare=choose(w,(0,1,2,12,13,14))
    rec=choose(w,(0,3,6,9,12,15,18,21))
    vote,shrink,_=sec.criteria(current)
    weak=(g0/g1.mean(1,True).clamp_min(1.e-45)).log().abs().clamp_max(20.)
    amp=(weak-1.2).relu()
    screen=choose(w-5.*stability.log()-amp[...,None]*
                  (torch.arange(32,device=h.device)<24)*4.,keys)
    pick=[b[:,:,k]for k in (0,12,30,3,6,9)]
    return torch.stack((*pick,bare,rec,limit(shrink[:,:,None],now_signal)[:,:,0],side,
                  voted,off,screen,test,now[:,:,0],now[:,:,2],now[:,:,3],akr,akr*0.),2)


@torch.no_grad()
def run(root,home,device,gaps=(14,),it=24):
    out=[]
    start=time.time()
    for p,d,g,h,q,y in old.studies(home,gaps,device):
        fields=torch.cat([respond(a,b,g,it)for a,b in zip(h.split(10),q.split(10))])
        v=old.ratios(fields,y,True)
        assert len(v)==len(NAMES)and np.isfinite(v).all()
        print(p,g,len(h),NAMES[np.argmin(v)],*["%.4f"%z for z in v],round(time.time()-start),flush=True)
        for k,z in zip(NAMES,v):
            out.append(dict(panel=p,gap=g,n=len(h),method=k,error=z))
    table(root/"dev.csv",out)
    print("end",flush=True)


if __name__=="__main__":
    job,path,device,*extra=sys.argv[1:]
    torch.set_num_threads(6 if device=="cpu"else 1)
    run(Path(job),Path(path),device,tuple(map(int,extra))or(14,))
