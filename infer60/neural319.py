"""H319. Direct history and conditional low-rank neural baselines.

Every learned rule observes 3991 scalars. Synthetic training cases,
batch order and validation metric are shared. The wall-clock and the
fixed-step comparisons start from the same weights and data stream.
"""
from pathlib import Path
import sys,numpy as np,torch,torch.nn as nn,torch.nn.functional as F
from . import teacher318 as b
from .registry import ar,table,save
from .report69 import archive
a=b.a
STAGE="neural319a"
SOURCE="e12d6f7338996a5f370abb6be4437bdc8a2b92ab4c6e8befd3764231681e72d3"
TICKS=("steps","clock")
MODELS=("Dense","Temporal","TimeFourier","Bilinear","Conditioned","Operator")
INPUT=a.INPUT
BATCH=256
STEPS=4096
SECONDS=24.
PROBES=6
BLOCK=16


def mlp(inw,w,out):
    return nn.Sequential(nn.Linear(inw,w),nn.GELU(),nn.Linear(w,w),nn.GELU(),nn.Linear(w,out))


class Fourier(nn.Module):
    def __init__(self,w):
        super().__init__()
        self.spec=nn.Parameter(torch.randn(6,w,w,2)*(.5/w)**.5)
        self.local=nn.Linear(w,w)

    def forward(self,x):
        u=torch.fft.rfft(x,dim=1)
        v=torch.bmm(u.transpose(0,1),torch.view_as_complex(self.spec)).transpose(0,1)
        return F.gelu(self.local(x)+torch.fft.irfft(v,n=10,dim=1))


class Reader(nn.Module):
    def __init__(self,name):
        super().__init__()
        self.name=name
        if name=="Dense":
            self.net=mlp(3991,360,16)
        elif name in ("Temporal","TimeFourier"):
            width=160 if name=="Temporal"else 112
            self.inp=nn.Linear(388,width)
            self.net=nn.Sequential(*(Fourier(width)for j in range(3)))if name=="TimeFourier"else nn.Sequential(
                nn.Conv1d(width,width,3,padding=1),nn.GELU(),nn.Conv1d(width,width,3,padding=1),nn.GELU())
            self.late=mlp(111,128,128)
            self.out=mlp(10*width+128,560,16)
        elif name in ("Bilinear","Conditioned"):
            self.basis=nn.Linear(3991 if name=="Bilinear"else 388,16*16,bias=False)
            self.context=mlp(3991,160 if name=="Bilinear"else 320,16)
        else:
            assert name=="Operator"
            self.basis=nn.Linear(388,16*48,bias=False)
            self.context=mlp(3991,300,48)

    def forward(self,z):
        if self.name=="Dense":return self.net(z)
        x=z[:,36:3916].reshape(-1,10,388)
        q=z[:,3916:]
        if self.name in ("Temporal","TimeFourier"):
            inside=self.inp(x)
            h=self.net(inside.transpose(1,2)).transpose(1,2)if self.name=="Temporal"else self.net(inside)
            f=self.late(torch.cat([z[:,:36],q],-1))
            return self.out(torch.cat([h.flatten(1),f],-1))
        # Conditional linear operator acting on the entire record or
        # the observed source. Operator uses a sign-invariant context.
        ctx=self.context(z)
        if self.name=="Operator":
            ctx=(ctx+self.context(-z))*.5
        v=self.basis(z if self.name=="Bilinear"else x[:,0])
        return (v.reshape(len(z),16,-1)@ctx.unsqueeze(-1)).squeeze(-1)


def normalize(x,y=None):
    scale=x[:,:3916].square().mean(1,True).sqrt().clamp_min(1.e-8)
    if y is None:return x/scale,scale
    return x/scale,y/scale


def center(x):
    return x-x.mean(-1,True)


def objective(yhat,y):
    # Sum of norms, scaled in units of the training-input RMS.
    delta=yhat-y
    loss=lambda e:(e.square().sum(-1)+1.e-10).sqrt().mean()
    return 80.*loss(center(delta))+16.*loss(delta)


def metrics(yhat,y):
    ratio=lambda g,h:float((g-h).norm(dim=-1).sum()/h.norm(dim=-1).sum())
    return ratio(center(yhat),center(y)),ratio(yhat,y)


def data(home,i):
    root=home/b.STAGE
    assert ar.stamp(root/"sealed.json")==SOURCE
    files=ar.get(root/"sealed.json")["files"][str(i)]
    records=[]
    for name in b.SPLIT:
        arr=ar.load(root/f"{i}_{name}.npz",files[name])
        records.append(normalize(*[torch.as_tensor(arr[j],device="cuda")for j in ("x","y")]))
    h,q=a.early.inputs(home,b.JOBS[i][0],INPUT)
    x=torch.cat([h[:,None].expand(-1,2,-1),q],-1).flatten(0,1).float()
    return records,normalize(x)


def predict(net,x):
    # Exact sign antisymmetrization applied uniformly to all rules.
    with torch.no_grad():
        return torch.cat([.05*(net(u)-net(-u))for u in x.split(512)])


def train(name,seed,records,public,ids):
    x,y=records[0]
    seed0=seed*13+775
    torch.manual_seed(seed0)
    tic=a.m.tick()
    net=Reader(name).to(x.device)
    params=sum(q.numel()for q in net.parameters())
    init={k:q.clone()for k,q in net.state_dict().items()}
    def update(j,opt):
        idx=ids[j]
        opt.zero_grad(set_to_none=True)
        u=net(x[idx])*.1
        val=objective(u,y[idx])
        val.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
    opt=torch.optim.AdamW(net.parameters(),lr=.0007)
    for j in range(8):update(j,opt)
    net.load_state_dict(init)
    opt=torch.optim.AdamW(net.parameters(),lr=.0007)
    tic1=a.m.tick()
    price={tag:0. for tag in TICKS};count={tag:0 for tag in TICKS}
    score={tag:[]for tag in TICKS}
    elapsed=0.
    done=0
    # One trajectory of updates, sampled on both axes. Validation and
    # checkpoint writes are excluded from the timed training budget.
    while elapsed<SECONDS or done<STEPS:
        start=a.m.tick()
        for j in range(done,done+BLOCK):
            update(j%len(ids),opt)
        elapsed+=a.m.tick()-start
        done+=BLOCK
        for tag,unit in (("steps",done/STEPS),("clock",elapsed/SECONDS)):
            if len(score[tag])<PROBES and unit*PROBES>=len(score[tag])+1-1.e-12:
                sh,raw=metrics(predict(net,records[1][0]),records[1][1])
                assert np.isfinite([sh,raw]).all()
                state={k:v.clone()for k,v in net.state_dict().items()}
                score[tag].append((sh+raw,done,elapsed,sh,raw,state))
                count[tag]=done;price[tag]=elapsed
        assert done<=131072
    t2=a.m.tick()
    rows=[];tests=[];stamps=[]
    for tag in TICKS:
        assert len(score[tag])==PROBES
        obj,it,dt,v1,v2,params0=min(score[tag],key=lambda q:q[0])
        net.load_state_dict(params0)
        sh,raw=metrics(predict(net,records[2][0]),records[2][1])
        moments=a.m.tick()
        pr=predict(net,public[0])*public[1]
        tests.append(pr.view(-1,2,16))
        infer=a.m.tick()-moments
        stamps.append(ar.sha(b"".join(p.detach().cpu().numpy().tobytes()for p in params0.values())))
        rows.append(dict(seed=seed,method=name,axis=tag,parameters=params,setup=tic1-tic,seconds=price[tag],
               updates=count[tag],total=t2-tic1,taken=it,when=dt,val_center=v1,val_raw=v2,shift_center=sh,shift_raw=raw,
               predict=infer,weight=stamps[-1],reviews=PROBES))
    return rows,tests

def run(root,home,i):
    k,seed=b.JOBS[i]
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    tic=a.m.tick()
    records,public=data(home,i)
    gen=torch.Generator(device="cuda").manual_seed(seed+11633)
    ids=torch.randint(len(records[0][0]),(32768,BATCH),device="cuda",generator=gen)
    order=ar.sha(ids.cpu().numpy().tobytes())
    tags=[];rows=[];preds=[]
    for name in MODELS:
        f=root/f"{i}_{name}.npz"
        tag=f.with_suffix(".json")
        if not tag.exists():
            rr,tests=train(name,seed,records,public,ids)
            sha=save(f,y=torch.stack(tests,2).cpu().numpy())
            ar.put(tag,dict(source=SOURCE,order=order,panel=k,rows=rr,sha=sha))
        z=ar.get(tag)
        assert (z["source"],z["panel"],z["order"])==(SOURCE,k,order)
        out=ar.load(f,z["sha"])["y"]
        preds.append(out)
        tags.extend(name+"_"+x for x in TICKS)
        for r in z["rows"]:
            rows.append(dict(panel=k,draw=order,**r))
        print(i,name,round(rows[-1]["val_center"],5),round(rows[-1]["shift_center"],5),
               rows[-1]["updates"],round(a.m.tick()-tic,2),flush=True)
    f=root/f"{i}.npz"
    sha=save(f,y=np.concatenate(preds,2))
    ar.put(f.with_suffix(".json"),dict(sha=sha,rows=rows,source=SOURCE,panel=k,seed=seed,seconds=a.m.tick()-tic,tags=tags))
    print("end",i,flush=True)


def seal(root,home):
    files={};rows=[];timing=[]
    for i,(k,s)in enumerate(b.JOBS):
        f=root/f"{i}.npz"
        r=ar.get(f.with_suffix(".json"))
        assert (r["panel"],r["seed"],r["source"],r["sha"])==(k,s,SOURCE,ar.stamp(f))
        if i:assert tags==r["tags"]
        tags=r.pop("tags")
        files[str(i)]=r["sha"]
        rows+=r.pop("rows");timing.append(r)
    assert len(rows)==8*len(MODELS)*2 and len(set(row["draw"]for row in rows))==4
    assert all(row["updates"]==STEPS if row["axis"]=="steps"else row["seconds"]>=SECONDS for row in rows)
    table(root/"budget.csv",rows)
    table(root/"times.csv",timing)
    for name in MODELS:
        results=[r for r in rows if r["method"]==name and r["axis"]=="clock"]
        print(name,results[0]["parameters"],*[round(np.mean([r[j]for r in results]),6)for j in ("updates","seconds","val_center","shift_center","predict")])
    ar.put(root/"sealed.json",dict(files=files,source=SOURCE,tags=tags,observed=INPUT))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["budget.csv","times.csv","sealed.json"],"pack319_")


if __name__=="__main__":
    name,path,i=sys.argv[1:]
    assert name==STAGE
    if i=="summary":seal(Path(name),Path(path))
    else:run(Path(name),Path(path),int(i))
