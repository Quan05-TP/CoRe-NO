"""Blind, per-request registration of subapertures. No speed map or target-medium calibration."""
from pathlib import Path
import time,sys,math
import numpy as np
import torch
from torch.nn import functional as F
from .linear348 import warm,load,reduce,resize,expand,right,spec,factors
from .registry import ar,table,save
from .report69 import archive
from .mesh303 import tick
ROOT="arrival356a"
def source_pair(k):return [i for i in range(3)if i!=k]

def hilbert(v):
    # Analytic signal, time-last, zero padding to suppress end effects.
    w=torch.fft.fft(F.pad(v,(32,32)),dim=-1)
    w[...,1:96]*=2
    w[...,97:]=0
    return torch.fft.ifft(w,dim=-1)[...,32:-32]
def tables(B):
    z=B.reshape(4096,128,128).transpose(1,2).float()
    strength=hilbert(z).abs()
    top,idx=strength.max(-1)
    # Parabolic sub-frame interpolation with bounded displacement.
    prev=strength.gather(-1,(idx-1).clamp_min(0).unsqueeze(-1)).squeeze(-1)
    nxt=strength.gather(-1,(idx+1).clamp_max(127).unsqueeze(-1)).squeeze(-1)
    dt=((nxt-prev)*.5/(2*top-prev-nxt).clamp_min(1e-12)).clamp(-.5,.5)
    return idx.float()+dt,top
def geometry():
    z=torch.arange(64,device="cuda").float()
    dep,src=torch.meshgrid(z-2,z+32,indexing="ij")
    x=torch.arange(128,device="cuda").float()
    dist=(dep.reshape(-1,1).square()+(src.reshape(-1,1)-x).square()).sqrt()
    return dep.flatten(),src.flatten(),x,dist

def extract(B):
    tau,amp=tables(B)
    depth,src,x,d=geometry()
    # A smoothed empirical estimate of time spent per cell. Drop isolated late peaks
    # and amplitudes too weak to register. The physical zero time is the first frame.
    ok=(d>=4)&(tau>=d*1.12)&(tau<=d*3.95)&(tau<124)
    slowness=(tau+.4)/(d+.1)
    conf=(amp/(amp.mean(1,keepdim=True)+1e-8)).clamp(.05,2.)*ok
    slope=(conf*slowness).sum()/conf.sum()
    def smooth(z):
        return F.avg_pool3d(z[None,None].reshape(1,1,64,64,128),(7,7,9),1,(3,3,4),count_include_pad=False).reshape(4096,128)
    a=smooth(conf)
    local=(smooth(conf*slowness)+slope*.15)/(a+.15)
    t=local*d-.4
    # Compare to and include a constant-speed model at the same inferred scale.
    return torch.stack([t,d*slope-.4]),dict(slope=slope.item(),valid=ok.float().mean().item(),
           correction=(local-slope).abs().mean().item(),mae=(t[ok]-tau[ok]).abs().median().item())
def raw(v):
    # Per-record normalization of the time-sensor field.
    z=v.reshape(-1,128,128).transpose(1,2).contiguous().float()
    return z/(z.square().mean((1,2),keepdim=True)+1e-12).sqrt()
def features(z):
    c=hilbert(z)
    e=c.abs()
    trend=F.avg_pool1d(e,5,1,2,count_include_pad=False)
    onset=F.relu(F.pad(torch.diff(trend,dim=-1),(1,0)))
    return torch.stack([z,c.imag,e,trend,onset],1)
def gather(x,t):
    # B signals, C channels, S sensors, 128 time bins. Delays BxJxS.
    n,c,s,_=x.shape
    assert t.shape[0]==n and t.shape[-1]==s
    ind=(t.clamp(0,126.99)+128*torch.arange(s,device=t.device)).contiguous().view(n,1,-1)
    left=ind.long()
    a=x.flatten(2).gather(2,left.expand(-1,c,-1))
    b=x.flatten(2).gather(2,(left+1).expand(-1,c,-1))
    out=a+(b-a)*(ind-left)
    return out.reshape(n,c,-1,s)*((t>=0)&(t<=127))[:,None]
def register(h,table):
    # One time dilation per query here. Operate on 32 x 32 x 32 coarse samples.
    n=len(h)
    tab=table.reshape(64,64,128)[1::2,1::2,1::4].reshape(1,1024,32)
    scales=torch.linspace(.65,1.4,21,device=h.device)
    times=((tab+.4)*scales.view(-1,1,1)-.4).reshape(1,-1,32)
    x=h[:,[0,3],1::4].contiguous()
    sample=gather(x,times.expand(n,-1,-1)).reshape(n,2,len(scales),1024,8,4)
    mean=sample.mean(-1)
    power=mean.square().mean(-1)
    # Normalize by usable depth and typical energy. A log penalty suppresses boundary maxima.
    focus=(power.square().mean(-1)+1e-5).log()-1.55*(power.mean(-1)+1e-4).log()
    adj=(scales.log()/.35).square()
    score=focus[:,0]+.45*focus[:,1]-.28*adj
    w=torch.softmax(6.*score,dim=1)
    scale=(scales*w).sum(1)
    return scale,score
def migrate(h,t):
    # 8 groups of 16 consecutive sensors.
    vals=gather(h,t).reshape(len(h),5,4096,8,16)
    mean=vals.mean(-1)
    c=mean[:,0:2].square().sum(1)/(vals[:,2].square().mean(-1)+.0001)
    res=torch.cat([mean,c.unsqueeze(1)],1)
    return res.permute(0,1,3,2).reshape(len(h),48,64,64)

def baseline_tables(home,held):
    from .project349 import factor
    basic=[]
    for m in source_pair(held):
        B=factor(home,m,"B")
        tau,diag=extract(B)
        basic.append(tau)
    return torch.stack(basic)
def pilot(root,home,i):
    start=warm()
    if i<3:
        from .project349 import factor
        B=factor(home,i,"B")
        tables,diag=extract(B)
        sha=save(root/f"table{i}.npz",data=tables.cpu().numpy())
        data=dict(index=i,info=diag,sha=sha)
        print("operator",i,diag,flush=True)
    else:
        m=(i-3)%3
        # Diagnose alignment on an allowed medium using a different allowed medium.
        ref=(m+1)%3
        from .project349 import factor
        B=factor(home,ref,"B")
        table,_=extract(B)
        x=load(home,m,"dev","x")[:192]
        true=reduce(load(home,m,"dev","y")[:192].double(),resize()).float()
        if i>=6:table=table[[1,0]]
        d=table[0]
        rows=[]
        for j,z in enumerate(x.split(16)):
            f=features(raw(z))
            scale,score=register(f,d)
            for name,rate in (("auto",scale),("none",torch.ones_like(scale))):
                time0=tick()
                a=migrate(f,(d[None]+.4)*rate[:,None,None]-.4)
                dt=tick()-time0
                assert torch.isfinite(a).all()
                truth=true[16*j:16*j+len(z)]
                v=a.view(len(z),6,8,4096)
                for k in range(6):
                    z1=v[:,k].abs().mean(1)
                    sim=F.cosine_similarity(z1,truth,dim=1)
                    rows.append(dict(m=m,ref=ref,constant=int(i>=6),metric=k,block=j,mode=name,
                        n=len(z),cos=sim.mean().item(),scale=rate.mean().item(),seconds=dt))
        data=dict(rows=rows)
    ar.put(root/f"{i}.json",data)
    print("end",i,round(tick()-start,1),flush=True)

def summary(root,home):
    docs=[ar.get(root/f"{i}.json")for i in range(8)]
    for m in range(3):
        assert ar.stamp(root/f"table{m}.npz")==docs[m]["sha"]
        print("slope",m,docs[m]["info"])
    rows=[r for d in docs[3:]for r in d["rows"]]
    table(root/"migration.csv",rows)
    for m in range(3):
        for name in ("none","auto"):
            q=[r for r in rows if r["m"]==m and r["mode"]==name and not r["constant"]]
            print(m,name,round(np.mean([r["scale"]for r in q]),3),[round(float(np.mean([r["cos"]for r in q if r["metric"]==i])),3)for i in range(6)])
    ar.put(root/"sealed.json",dict(tables=docs[:3],migration=ar.stamp(root/"migration.csv")))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["migration.csv","sealed.json"],"pack356_")
if __name__=="__main__":
    root,home,job=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
    assert root.name==ROOT
    if job=="summary":summary(root,home)
    else:pilot(root,home,int(job))
