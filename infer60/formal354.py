"""Joint-adaptation paired budget test. Fit on line images only, hold all test inputs back."""
import sys,math,time
from pathlib import Path
import torch
import numpy as np
from . import direction353 as a
from .registry import ar,save,table
from .mesh303 import tick
from .report69 import archive
ROOT="formal354a"
SEEDS=(391,3619,1765,821,6124,3789,3352,4610)
AXES=("updates","seconds")
KINDS=("Free","Range","Split","Soft","Adaptive","UNet","FNO","Global","AdaptiveUNet","AdaptiveFNO")
class Adaptive(a.Model):
    def __init__(self,k):
        super().__init__({"AdaptiveUNet":"UNet","AdaptiveFNO":"FNO"}.get(k,k))
        self.kind=k
    def forward(self,v,h,u,g,b):
        if self.kind not in ("Adaptive","Global","AdaptiveUNet","AdaptiveFNO"):
            return super().forward(v,h,u,g,b)
        n=len(v)
        inp=torch.cat([a.pack(v),h.view(1,1,64,64).expand(n,1,64,64),u.view(n,1,64,64),
                    self.grid.expand(n,2,64,64),b.reshape(n,2,64,64)*30],1)
        d=a.unpack(self.net(inp))*.15
        z=a.reduce(d,self.R)
        # Perturbation of a measurement-informed estimate under a second solver.
        # Orthogonal complement is unchanged. A local, data-dependent estimate of
        # ambiguity attenuates changes inside the range.
        disagreement=a.reduce((v[:,0]-v[:,1]).flatten(1),self.R).square().reshape(n,1,64,64)
        signal=a.reduce(v[:,0].flatten(1),self.R).square().reshape(n,1,64,64)
        def energy(s):
            if self.kind=="Global":return s.mean((2,3),keepdim=True)
            return torch.nn.functional.avg_pool2d(s,9,1,4,count_include_pad=False)
        noise=energy(disagreement)
        scale=energy(signal)
        # 2.5 percent RMS solver disagreement gives half weight at high energy.
        w=noise/(noise+.025**2*(scale+.01)+1.e-8)
        # At high ambiguity use the directional posterior residual.
        update=w.flatten(1)*(z+b[:,1]-z@g[1])
        return v[:,0].flatten(1)+d+a.expand(update-z,self.D)
STEPS=4608
LIMIT=60.
BLOCK=8
REVIEWS=6
MAX=32768
BATCH=24
def schedule(steps,elapsed):
    # One common schedule, constant LR, no reliance on knowledge of device speed.
    return .001
def fit(root,slot,k,tr,dev,fold,ix,h):
    seed=SEEDS[slot]
    torch.manual_seed(37*seed+1993)
    start=tick()
    net=Adaptive(k).cuda()
    par=sum(p.numel()for p in net.parameters())
    init={name:v.clone()for name,v in net.state_dict().items()}
    optim=a.opt(net,schedule(0,0.))
    for j in range(8):a.update(net,optim,tr[fold[j]],ix[j])
    net.load_state_dict(init)
    optim=a.opt(net,schedule(0,0.))
    warm=tick()-start
    steps=0
    elapsed=0.
    checked=[[],[]]
    selected=[None,None]
    val_seconds=[0.,0.]
    while min(map(len,checked))<REVIEWS:
        start=tick()
        for j in range(steps,steps+BLOCK):
            loss=a.update(net,optim,tr[fold[j]],ix[j])
        block=tick()-start
        elapsed+=block
        steps+=BLOCK
        assert steps<=MAX
        targets=[i for i,p in enumerate((steps/STEPS,elapsed/LIMIT))
                 if len(checked[i])<REVIEWS and p*REVIEWS>=len(checked[i])+1-1e-12]
        if not targets:continue
        before=tick()
        risks=[a.metrics(a.estimate(net,d),d[-1])[0]for d in dev]
        assert np.isfinite(risks).all()
        duration=tick()-before
        risk=float(np.mean(risks))
        for i in targets:
            row=dict(seed=seed,kind=k,axis=AXES[i],review=len(checked[i])+1,step=steps,time=elapsed,
                     validation=risk,lens=risks[0],iso=risks[1],aniso=risks[2],block=block)
            if selected[i]is None or risk<selected[i][0]["validation"]:
                selected[i]=(row,{name:v.clone()for name,v in net.state_dict().items()})
            checked[i].append(row)
            val_seconds[i]+=duration
    out=[]
    for i in range(2):
        q,w=selected[i]
        fname=f"w{slot}_{k}_{i}.npz"
        sha=save(root/fname,**{name:v.cpu().numpy()for name,v in w.items()})
        final=checked[i][-1]
        out.append(dict(**q,updates=final["step"],seconds=final["time"],last_block=final["block"],
                        reviews=len(checked[i]),setup=warm,val_seconds=val_seconds[i],minibatch=BATCH,
                        params=par,file=fname,sha=sha,order=h))
    return dict(curves=checked[0]+checked[1],decisions=out)
def run(root,home,slot):
    start=time.perf_counter()
    a.settings()
    tr,dev=a.read(home)
    f,ix,h=a.order(SEEDS[slot]+6039,MAX,BATCH)
    print("loaded",slot,tick()-start,flush=True)
    for j in range(len(KINDS)):
        k=KINDS[(slot+j)%len(KINDS)]
        receipt=root/f"slot{slot}_{k}.json"
        if receipt.exists():
            check(root,slot,k)
            continue
        result=fit(root,slot,k,tr,dev,f,ix,h)
        ar.put(receipt,result)
        print("trained",slot,k,round(tick()-start,1),*(round(r["validation"],5)for r in result["decisions"]),flush=True)
    print("end",slot,tick()-start,flush=True)
def check(root,slot,k):
    d=ar.get(root/f"slot{slot}_{k}.json")
    assert len(d["decisions"])==2 and len(d["curves"])==REVIEWS*2
    for i,row in enumerate(d["decisions"]):
        assert row["axis"]==AXES[i] and row["seed"]==SEEDS[slot] and row["kind"]==k
        assert ar.stamp(root/row["file"])==row["sha"]
        assert row["reviews"]==REVIEWS
        if i==0:assert row["updates"]==STEPS
        else:assert 0<=row["seconds"]-LIMIT<=row["last_block"]+1e-6
        assert row["validation"]==min(t["validation"]for t in d["curves"]if t["axis"]==AXES[i])
    return d
def summary(root,home):
    rows=[]
    curves=[]
    for i in range(len(SEEDS)):
        part=[check(root,i,k)for k in KINDS]
        assert len({r["order"]for q in part for r in q["decisions"]})==1
        for q in part:
            rows+=q["decisions"]
            curves+=q["curves"]
    results=[]
    for axis in AXES:
        for k in KINDS:
            q=[r for r in rows if r["kind"]==k and r["axis"]==axis]
            assert len(q)==len(SEEDS)
            p={x:float(np.mean([r[x]for r in q]))for x in ("validation","lens","iso","aniso","params","updates","seconds")}
            results.append(dict(kind=k,axis=axis,**p))
    table(root/"budget.csv",rows)
    table(root/"curves.csv",curves)
    table(root/"dev.csv",results)
    ar.put(root/"sealed.json",dict(features=a.SEAL,order=KINDS,seeds=SEEDS,axes=AXES,steps=STEPS,
           cap=LIMIT,block=BLOCK,reviews=REVIEWS,hash=ar.stamp(root/"budget.csv")))
    print("locked",ar.stamp(root/"sealed.json"),flush=True)
    print((root/"dev.csv").read_text())
    archive(home,root,["dev.csv","budget.csv","curves.csv","sealed.json"],"pack354_")
if __name__=="__main__":
    root,home,job=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
    assert root.name==ROOT
    if job=="summary":summary(root,home)
    else:run(root,home,int(job))
