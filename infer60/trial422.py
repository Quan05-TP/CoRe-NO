"""Architecture development only on published training and validation arrays."""
from pathlib import Path
import sys,math,torch,numpy as np
from .registry import ar,table,save
from .report69 import archive
from .mesh303 import tick
from . import data413 as d,reliable421 as net
ROOT="trial422a"
@torch.no_grad()
def evaluate(model,vals):
    rows=[]
    model.eval()
    for a,b,m,y in zip(*[u.split(64)for u in vals]):
        z=model(a,b,m)
        rows.append(d.accuracy(z,y))
    model.train()
    r=torch.cat(rows)
    scores=r.mean(0).tolist()
    assert torch.isfinite(r).all()
    return dict(zip(("mua","mus","structure_a","structure_s"),scores),joint=float(r.mean()),mean=float(r[:,:2].mean()))
def build(key,seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    torch.set_num_threads(1)
    return net.Model(key).cuda()
def sector(m,p,rng):
    # Independent randomized occlusions. Ensure nonempty support.
    v=torch.randn((len(m),2),device="cuda",generator=rng)
    q=(p[:,:,:2]*v[:,None]).sum(-1)
    direction=torch.rand((len(m),1),device="cuda",generator=rng)
    cut=m&(q<0.)
    return torch.where((direction<.24)&cut.any(1,keepdim=True),cut,m)
def train(root,home,i):
    key=net.METHODS[i]
    model=build(key,27761)
    train=d.load(home,"train")
    val=d.batch(d.load(home,"val",2048))
    print("start",i,key,sum(p.numel()for p in model.parameters()),flush=True)
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.005,foreach=True)
    rng=torch.Generator(device="cuda").manual_seed(26681)
    t=tick();cost=0.;rows=[];steps=7200
    for j in range(1,steps+1):
        x,p,m,y=d.sample(train,rng,48)
        m=sector(m,p,rng)
        x=x*m[...,None];p=p*m[...,None]
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            z=model(x,p,m)
        err=z-y
        loss=(err.square().mean()+.3*(err-err.mean((1,2,3),keepdim=True)).square().mean())
        loss=loss+.025*net.risk_loss(model,err)
        loss.backward()
        gn=torch.nn.utils.clip_grad_norm_(model.parameters(),1.5)
        lr=.001*(min(1.,.08+j/180.))*(.10+.45*(1.+math.cos(math.pi*j/steps)))
        opt.param_groups[0]["lr"]=lr
        opt.step()
        if j in (1,20,100)or j%800==0:
            elapsed=tick()-t-cost
            assert torch.isfinite(gn)and torch.isfinite(loss)
            print("step",i,j,round(elapsed,2),round(float(loss),6),round(float(gn),5),flush=True)
            if j>=100:
                t0=tick()
                score=evaluate(model,val)
                cost+=tick()-t0
                row=dict(method=key,step=j,train=elapsed,valid=cost,loss=float(loss),**score)
                rows.append(row)
                print("eval",i,j,round(elapsed,2),*[round(v,5)for v in score.values()],flush=True)
    # Keep weights on GPFS only. All end states are included.
    stamp=save(root/f"weights{i}.npz",**{k:v.detach().cpu().numpy()for k,v in model.state_dict().items()})
    ar.put(root/f"r{i}.json",dict(rows=rows,sha=stamp,method=key,peak=torch.cuda.max_memory_allocated()))
    print("end",i,key,round(tick()-t,3),flush=True)
def summary(root,home):
    records=[ar.get(root/f"r{i}.json")for i in range(8)]
    for i,r in enumerate(records):
        assert ar.stamp(root/f"weights{i}.npz")==r["sha"]
        print(r["method"],*[round(r["rows"][-1][k],5)for k in ("mean","joint","train")])
    table(root/"dev.csv",[q for r in records for q in r["rows"]])
    ar.put(root/"sealed.json",dict(data=d.LOCK,records=records))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["dev.csv","sealed.json"],"pack422_")
if __name__=="__main__":
    root,home,job=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
    assert root.name==ROOT
    if job=="summary":summary(root,home)
    else:train(root,home,int(job))
