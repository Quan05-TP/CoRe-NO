"""H263. Leave-one-family-out training on the open folds only."""
from . import model262 as n,features261 as f
from .registry import ar,table
from .report69 import archive
from pathlib import Path
import numpy as np,torch,sys,math
STAGE="transfer263a"
PARENTS=["712bd14c6ffddb5435046bfc066a6d795bee77722832b47fcb15ef0be4bc2905","0762ab6342102e2ee89d7cf21f87584ea0a00f431043c7e0782c2120d2a6a693","bc265758385464e0699dc1c10382dc1b3c09717fa6f752338ce2d19bcd8baf58","de4486d0fcc6cd5e98d7e15ecf9494d7c53d409d27c65983e1d300f7cdd6523e","418c42ec6de2dce9f49c8c9b548ee3eedac7a5f8aff55c70547a3af524ebac03"]
MILESTONES=(96,192,384,768,1536)
TESTS=n.METHODS
SEED=263793


def dataset(home,group):
    import time
    for j in range(600):
        if (home/f.STAGE/"sealed.json").exists():break
        time.sleep(2.)
    doc=ar.get(home/f.STAGE/"sealed.json")
    assert doc["parents"]==PARENTS
    data=n.frames(home,range(24),groups=[j for j in range(8)if j!=group],doc=doc)
    dev=n.frames(home,range(24,26),doc=doc)
    stats=n.normalize(data)
    train=n.convert(data,stats,True)
    # One trajectory cluster per sample. Every request is independent.
    idx=torch.arange(len(train[0]),device="cuda").view(7,-1)[:,:256].flatten()
    tt={k:v[idx]for k,v in data.items()}
    return train,n.dimensions(data),[("dev",dev,n.convert(dev,stats))]


@torch.no_grad()
def evaluate(key,net,parts,i,step,rows):
    modes={"Resolvent":("base","no_order","no_projection","unregularized","anchor","solve"),"Bridge":("base","anchor","no_projection","solve"),"Robust":("base","no_risk","no_median"),"Evidence":("base","collapsed","no_risk")}.get(key,("base",))
    for side,ds,src in parts:
        output=[]
        for j in range(0,len(src[0]),256):
            x,g,r,m=[v[j:j+256]for v in src[:4]]
            output.append(net(x,g,r,m))
        out=torch.cat(output,0)
        for mode in modes:
            pred,rad,wt=n.answer(key,out,src[4],src[3],src[5],mode)
            z=pred*ds["scale"][:,None]
            y=ds["y"]
            err=(z-y).norm(dim=-1)
            mag=y.norm(dim=-1)
            err=err.view(8,-1).sum(1)/mag.view(8,-1).sum(1)
            values=[float(a)for a in err]
            weights=wt.mean(-1)
            rows.append(dict(method=key,mode=mode,slot=i,side=side,step=step,
                    avg=float(err.mean()),entropy=float(-(weights*weights.clamp_min(1.e-9).log()).sum(1).mean()),
                    gain=float(z.norm(dim=1).sum()/mag.sum()),**dict(zip(f.a.data.GROUPS,values))))


def fit(key,train,dims,parts,i,seed,rows):
    torch.manual_seed(seed)
    net=n.Net(*dims).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.015,fused=True)
    g=torch.Generator(device="cuda").manual_seed(712459+seed)
    steps=max(MILESTONES)
    sample=torch.randint(len(train[0]),(steps,n.BATCH),generator=g,device="cuda")
    start=n.ticks()
    for j in range(steps):
        if j%16==0:
            opt.param_groups[0]["lr"]=.00016+.00134*math.cos(math.pi*.5*j/steps)**2
        idx=sample[j]
        x,g,r,m,z,coef,y,band=[v[idx]for v in train]
        opt.zero_grad(set_to_none=True)
        out=net(x,g,r,m)
        loss=n.objective(key,out,z,m,coef,y,band)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
        opt.step()
        if j+1 in MILESTONES:
            evaluate(key,net.eval(),parts,i,j+1,rows)
            net.train()
            assert torch.isfinite(loss)
            print(key,j+1,n.ticks()-start,round(rows[-1]["avg"],5),flush=True)


def run(root,home,i):
    torch.backends.cuda.matmul.allow_tf32=False
    f.a.d.b.timecheck()
    train,dims,parts=dataset(home,i)
    print("ready",i,dims,flush=True)
    seed=SEED
    kinds=TESTS[i%len(TESTS):]+TESTS[:i%len(TESTS)]
    for key in kinds:
        filename=root/f"curve{i}_{key}.csv"
        if not filename.exists():
            rows=[]
            fit(key,train,dims,parts,i,seed,rows)
            table(filename,rows)
    print("end",i,flush=True)


def seal(root,home):
    rows=[r for i in range(8)for k in TESTS for r in f.a.rep.read(root/f"curve{i}_{k}.csv")]
    table(root/"curves.csv",rows)
    summary=[]
    for k,m in sorted(set((r["method"],r["mode"])for r in rows)):
        selected=[r for r in rows if r["method"]==k and r["mode"]==m]
        for step in MILESTONES:
            item=dict(method=k,mode=m,step=step)
            cells=[r for r in selected if int(r["step"])==step]
            assert len(cells)==8
            held=[]
            other=[]
            for r in cells:
                j=int(r["slot"])
                held.append(float(r[f.a.data.GROUPS[j]]))
                other.append(np.mean([float(r[label])for u,label in enumerate(f.a.data.GROUPS)if u!=j]))
                item[f.a.data.GROUPS[j]]=held[-1]
            item.update(held=np.mean(held),other=np.mean(other))
            summary.append(item)
        print(k,m,*[round(s["held"],4)for s in summary[-len(MILESTONES):]])
    table(root/"overview.csv",summary)
    archive(home,root,["overview.csv","curves.csv"],"pack263_")


if __name__=="__main__":
    folder,home,i=sys.argv[1:]
    assert folder==STAGE
    if i=="summary":seal(Path(folder),Path(home))
    else:run(Path(folder),Path(home),int(i))
