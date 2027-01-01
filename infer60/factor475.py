"""Secondary 2x4 matched SNIST study after opening H473, not a second blind test."""
from pathlib import Path
import sys,math,torch,numpy as np
from torch import nn
from . import shot472 as v
from .registry import ar,table,save
from .report69 import archive
from .mesh303 import tick
ROOT="factor475a"
SEEDS=(5113,9689,38609)
BUDGETS=v.BUDGETS
METHODS=tuple(a+"_"+b for a in ("hard","adaptive")for b in ("lag","null","shuffled","demod"))
LOCK="9b9ed0e16a0a5577e564604ab410dd7b1862760604ffacb1fdcb9770e48dccc6"
def jobs(i):
    for j,seed in enumerate(SEEDS):
        mode=BUDGETS[(i//4+j)%2]
        for r in range(2):
            yield METHODS[4*((r+j)%2)+(i%4+j)%4],seed,mode
class Factor(nn.Module):
    def __init__(self,x,k):
        super().__init__()
        self.filt,self.mode=k.split("_")
        self.register_buffer("prior",v.h.spectrum(x))
        self.base=v.p.Phase("gap").base
        self.register_buffer("perm",torch.tensor([2,15,6,18,9,1,11,0,13,3,17,10,5,19,8,14,4,16,7,12]))
        f=torch.fft.fftfreq(271,device=x.device)
        self.register_buffer("mask",((f.abs()>.043)&(f.abs()<.181))[:,None])
    def forward(self,x):
        if self.filt=="adaptive":
            y=v.h.filter_trace(x,self.prior)
        else:y=torch.fft.ifft(torch.fft.fft(x,dim=1)*self.mask,dim=1).real
        w=v.e.analytic(y)
        u=w.real;b=w.imag
        a=[x,y,b,w.abs().log1p()]
        # The same local network receives four native channels and four comparator channels.
        if self.mode=="null":a=a*2
        elif self.mode=="shuffled":
            i=self.perm
            u,b=u[:,:,i],b[:,:,i]
            a.extend([*v.p.rel(u,b,1),*v.p.rel(u,b,2)])
        elif self.mode=="lag":a.extend([*v.p.rel(u,b,1),*v.p.rel(u,b,2)])
        else:
            c,d=v.p.rel(u,b,1)
            # Compare two paths over the same receiver span with local carrier removal.
            n=c.roll(-1,-1)
            m=d.roll(-1,-1)
            a.extend([c,d,c*n+d*m,d*n-c*m])
        return self.base(torch.stack(a,1))
def build(x,y,k,seed):
    torch.manual_seed(seed)
    m=v.e.Model(x,y,"resnet")
    m.net=Factor(x,k)
    m.key=k
    return m.to(x.device)
def run(root,home,i):
    start=tick()
    v.e.configure()
    assert ar.stamp(home/v.ROOT/"sealed.json")==LOCK
    x,y,_,_=v.e.trainset(home,False)
    hold,src=v.inputs(home)
    assert src==ar.get(home/v.ROOT/"inputs.json")["source"]
    v.build=build
    for job in jobs(i):v.fit(root,i,*job,x,y,hold)
    print("end",i,round(tick()-start,2),flush=True)
def summary(root,home):
    rows=[v.record(root,i,*j)for i in range(8)for j in jobs(i)]
    assert len(rows)==len(set((r["method"],r["seed"],r["budget"])for r in rows))==48
    assert len(set(r["sha"]for r in rows))==48
    assert len(set(r["parameters"]for r in rows))==1
    for b in BUDGETS:
        for seed in SEEDS:
            assert len(set(r["slot"]//4 for r in rows if r["seed"]==seed and r["budget"]==b))==1
    table(root/"timing.csv",rows)
    ar.put(root/"sealed.json",dict(previous=LOCK,records=rows,post_hoc=True))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["timing.csv","sealed.json"],"pack475_")
if __name__=="__main__":
    root,home,job=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
    assert root.name==ROOT
    if job=="summary":summary(root,home)
    else:run(root,home,int(job))
