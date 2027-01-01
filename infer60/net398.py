"""Per-acquisition masked neural control on full time histories and all colors."""
import math,time,sys,numpy as np
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from . import acquire386 as a,array387 as v,kin388 as h,value394 as c
from .registry import ar,table
ROOT="net398a"
def reservoir(d,tr,te):
    pitch=np.median(np.diff(d.angle))
    diff=d.angle[tr][None,:]-d.angle[te][:,None]
    s=lambda x:np.arctan2(np.sin(x),np.cos(x))/pitch
    pos=s(diff);neg=s(diff-np.pi)
    def pick(delta,n):
        # Always use the n closest sites, ordered by signed distance.
        near=np.argsort(abs(delta),1)[:,:n]
        return np.take_along_axis(near,np.argsort(np.take_along_axis(delta,near,1),1),1)
    q,r=pick(pos,6),pick(neg,4)
    offsets=np.concatenate([np.take_along_axis(pos,q,1),np.take_along_axis(neg,r,1)],1)
    return np.concatenate([q,r],1),offsets
class Block(nn.Module):
    def __init__(self,ch,k):
        super().__init__()
        self.seq=nn.Sequential(nn.Conv1d(ch,ch,5,dilation=k,padding=2*k),nn.SiLU(),nn.Conv1d(ch,ch,1))
    def forward(self,x):
        return x+.5*self.seq(x)
class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem=nn.Conv1d(11*5+20+3,48,1)
        self.net=nn.Sequential(*[Block(48,k)for k in (1,2,4,8,16,32,4,1)])
        self.head=nn.Conv1d(48,5,3,padding=1)
    def forward(self,x,loc,clock,base):
        u=torch.cat([x.flatten(1,2),loc[:,:,None].expand(-1,-1,x.size(-1)),clock.expand(len(x),-1,-1)],1)
        return base+self.head(self.net(self.stem(u)))
def infer(d,z,kind,steps=384):
    torch.manual_seed(127773)
    torch.cuda.manual_seed_all(127773)
    tr,te=a.mask(d.n,kind)
    gen=np.random.default_rng(10832)
    mid=d.radius.mean()*a.FS/d.c-v.SAMPLES[0]
    t=np.arange(v.Q)-mid
    vclk=np.stack([t/650.,np.exp(-.5*(t/235.)**2),np.exp(-.5*((abs(t)-370.)/55.)**2)])
    mirror=(round(2*mid)-np.arange(v.Q))%v.Q
    cpu=time.monotonic()
    # Each pseudo-test omits receivers before displacement and normalization.
    def design(train,target,hidden=None):
        inp=z[:,train]
        q,w=reservoir(d,tr[train],target)
        x,phi=c.shifted(d,inp,tr[train])
        y=v.invert(x,False)
        sig=np.mean(y*y,(1,2),keepdims=True)**.5
        y=y/(sig+1.e-16)
        common=y.mean(1)
        y=y-common[:,None]
        out=y[:,q].transpose(1,2,0,3).copy()
        out[:,6:]=out[:,6:][:,:,:,mirror]
        kern=np.exp(-.5*(w[:,:6]/2.)**2)
        base=np.einsum("nd,ndct->nct",kern,out[:,:6])/(kern.sum(1)[:,None,None]+.025)
        features=np.concatenate([out,np.broadcast_to(common,(len(q),1,*common.shape))],1)
        loc=np.concatenate([np.tanh(w/3.),np.tanh(w/24.)],axis=1)
        if hidden is None:return features,loc,base,(phi[target],sig,common)
        ref=(v.invert(z[:,hidden]*phi[target],False)/(sig+1.e-16)-common[:,None]).transpose(1,0,2)
        return features,loc,base,ref
    pieces=[]
    for j in range(8):
        if j<4:
            valid=np.arange(len(tr))%4==j
        else:
            adj=np.arange(len(tr))+.5
            valid=abs(adj-len(tr)*(j-3.5)/4)<.108*len(tr)
        pieces.append(design(~valid,tr[valid],valid))
    foot,loc,baseline,state=design(np.ones(len(tr),bool),te)
    dev=lambda x:torch.as_tensor(x,dtype=torch.float32,device="cuda")
    X,L,B,Y=[dev(np.concatenate(q)) for q in zip(*pieces)]
    del pieces
    clock=dev(vclk)[None]
    model=Network().cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.005)
    schedule=torch.optim.lr_scheduler.OneCycleLR(opt,.0025,total_steps=steps,pct_start=.09)
    amp=torch.cuda.is_bf16_supported()
    outputs={};audit=[]
    for j in range(steps):
        idx=torch.randint(0,len(X),(40,),device="cuda")
        lo=int(gen.integers(0,1521));sl=slice(lo,lo+512)
        target=Y[idx,:,sl]
        with torch.autocast("cuda",dtype=torch.bfloat16,enabled=amp):
            est=model(X[idx,:,:,sl],L[idx],clock[:,:,sl],B[idx,:,sl])
        w=1.+clock[:,1:2,sl]*1.5
        err=(est.float()-target)*w
        loss=err.square().mean()+4.*torch.diff(err,dim=2).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        schedule.step()
        if (j+1) in (steps//3,steps):
            with torch.no_grad():
                out=[]
                for k in range(0,len(foot),16):
                    sel=slice(k,k+16)
                    out.append(model(dev(foot[sel]),dev(loc[sel]),clock,dev(baseline[sel])).cpu().numpy())
                val=np.concatenate(out).transpose(1,0,2)
                phi,sig,common=state
                pred=np.fft.rfft((val+common[:,None])*sig,axis=-1)[...,v.USED]/phi
                assert np.isfinite(pred).all()
                outputs["MaskEarly"if j+1<steps else"MaskNet"]=pred
                audit.append(dict(step=j+1,loss=float(loss),seconds=time.monotonic()-cpu))
    return outputs,audit
def run(root,home,i):
    t=time.monotonic()
    rows=[]
    for j in range(2):
        d=v.measured(home,j)
        for k in range(i,12,4):
            obj=a.DEV[k//2];kind=a.MASKS[k%2]
            tr,te=a.mask(d.n,kind)
            z=v.preprocess(d.observed(obj,kind))
            pred,stat=infer(d,z,kind)
            all0=v.preprocess(d.development(obj))
            scores=v.metrics(d,z,all0[:,te],pred,tr,te,v.cart(d,48))
            for (name,q),r in zip(scores.items(),stat):
                rows.append(dict(device=j,layout=kind,subject=obj,method=name,**r,**dict(zip(v.KEYS,q.mean(0)))))
            print(j,kind,obj,round(stat[-1]["seconds"],2),round(time.monotonic()-t,1),flush=True)
    for j in range(2):
        sub=[r for r in rows if r["device"]==j]
        ar.put(root/f"r{i+4*j}.json",dict(rows=sub))
    print("end",i,flush=True)
if __name__=="__main__":
    root,home,job=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
    assert root.name==ROOT
    if job=="summary":h.report(root,home,"pack398_")
    else:run(root,home,int(job))
