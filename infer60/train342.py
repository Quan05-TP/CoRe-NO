"""H342. Paired simulation training for transfer of signed discrepancy operators."""
import sys,torch,numpy as np
from torch import nn
from pathlib import Path
from . import features341 as a
from .registry import ar,table,save
from .report69 import archive
from .mesh303 import tick
STAGE="train342a"
LOCK="a29417c5a4893c527bdad0db38ee84135c5c3a457a24992bec63860de5a0742f"
N=len(a.NAMES)
C=a.C
AXES=("steps","clock")
TYPES=("Common","Split","Span","Conditional","Guard","Directional")
STEPS=3072
SECONDS=9.
BLOCK=16
PROBES=6
BATCH=256
SEEDS=(175,603,2829,9221,3417,7161,5117,1947)
def load(home):
    root=home/a.STAGE
    assert ar.stamp(root/"sealed.json")==LOCK
    d=ar.get(root/"sealed.json")
    assert d["basis"]==list(a.NAMES) and d["sources"]==a.SOURCES
    def part(keys,train):
        batch=[]
        fields=["x","p","s"]+(["y"]if train else [])
        for tag in keys:
            name=tag+".npz"
            f=ar.load(root/name,d["files"][name])
            assert train==("y"in f)
            batch.append(tuple(torch.as_tensor(f[k],device="cuda")for k in fields))
        return [torch.stack(z)for z in zip(*batch)]
    sims=part([f"{i}_{j}"for j in range(10)for i in range(8)],True)
    test=part([f"{i}_{j}"for j in range(10,15)for i in range(8)],False)
    real=part(["p0","p1"],False)
    # Corresponding coefficient draws across meshes and equations remain together.
    train=[q[:,:80].flatten(0,2)for q in sims]
    dev=[q[:,80:].flatten(0,2)for q in sims]
    assert len(train[0])==12800 and len(dev[0])==2560
    return train,dev,[q.flatten(0,2)for q in test],[q.flatten(0,2)for q in real]

def pack(x,p,s,y=None):
    b=p[:,a.R:a.R+1]
    delta=p-b
    dc=C(delta)
    dm=delta.mean(-1)*4.
    # Shape changes live in the span of candidate disagreements. Their
    # frame inverse maps learned directional inner products to a vector.
    ns=a.n(dc)
    V=dc/(ns+.04*s[:,:1])[...,None]
    I=torch.eye(16,device=x.device,dtype=V.dtype)
    R=torch.linalg.solve(V.mT@V+.30*I,V.mT).mT
    coef=(ns/s[:,:1]).clamp_max(20.)
    guard=(V@R.mT).diagonal(dim1=-2,dim2=-1).clamp(0,1.)
    sign=dm/(dm.abs()+.04*s[:,1:])
    parts=(x,(dc/s[:,:1,None]).float(),(dm/s[:,1:]).float(),R.float(),coef.float(),guard.float(),sign.float())
    assert all(z.isfinite().all()for z in parts)
    if y is None:return parts
    e=y-b[:,0]
    target=torch.cat([C(e)/s[:,:1],e.sum(-1,True)/4./s[:,1:]],-1)
    return (*parts,target.float())


class Read(nn.Module):
    def __init__(self,dim,kind):
        super().__init__()
        self.kind=kind
        self.model=nn.Sequential(nn.Linear(dim,256),nn.LayerNorm(256),nn.SiLU(),
            nn.Linear(256,192),nn.LayerNorm(192),nn.SiLU(),nn.Linear(192,4*N+2))

    def forward(self,x,dc,dm,R,coef,guard,sign):
        # Common features, shape and parameter count. Each head uses
        # the same sized matrices as its paired competitor.
        y=self.model(x)
        u,v,a1,b1=y[:,:4*N].view(-1,4,N).unbind(1)
        us=torch.softmax(u,1)
        vs=torch.softmax(v,1)
        z1=(us[:,None]@dc)[:,0]
        z2=(vs*dm).sum(1,True)
        gate=torch.sigmoid(y[:,-2:])
        proj=(a1.tanh()[:,None]@R)[:,0]
        mean=(b1.tanh()*sign).mean(1,True)
        if self.kind=="Common":
            z2=(us*dm).sum(1,True)
        if self.kind=="Span":
            z1=proj*2.;z2=mean*2.
        if self.kind=="Conditional":
            z1=z1*gate[:,:1];z2=z2*gate[:,1:]
        if self.kind=="Guard":
            z1=z1+gate[:,:1]*proj
            z2=z2+gate[:,1:]*mean
        if self.kind=="Directional":
            # A residual correction in identifiable directions. A calibrated
            # perturbation of a mixture can use negative combination weights.
            spread=guard.sqrt()*(coef/(coef+.1))
            update=2.*(a1.tanh()*spread)[:,None]@R
            z1=z1+gate[:,:1]*update[:,0]
            z2=z2+gate[:,1:]*2.*mean
        return torch.cat([C(z1),z2],1)


def objective(y,target):
    d=y-target
    a=d[:,:16].norm(dim=1)
    b=d[:,16].abs()
    return ((.06+a).log()+.75*(.06+b).log()).mean()
def restore(z,p,s):
    return p[:,a.R]+C(z[:,:16].double())*s[:,:1]+z[:,16:].double()*s[:,1:]/4.
def metrics(y,t):
    d=(y-t).reshape(80,-1,16)
    q=t.reshape(80,-1,16)
    shape=a.n(C(d)).sum(1)/a.n(C(q)).sum(1)
    raw=a.n(d).sum(1)/a.n(q).sum(1)
    return float(shape.mean()),float(raw.mean()),float((shape.log()+raw.log()).mean())

def train(root,i,j,net,packs,dev,test,real,idx,seed):
    tr,vd,te,rp=packs
    def step(optimizer,l):
        ids=idx[l%len(idx)]
        batch=[p[ids]for p in tr]
        optimizer.zero_grad(set_to_none=True)
        loss=objective(net(*batch[:-1]),batch[-1])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        optimizer.step()
    def optim():return torch.optim.AdamW(net.parameters(),lr=.0008,weight_decay=.004)
    start=tick()
    init={k:v.clone()for k,v in net.state_dict().items()}
    op=optim()
    for l in range(8):step(op,l)
    net.load_state_dict(init)
    op=optim()
    warm=tick()-start
    checks={k:[] for k in AXES}
    elapsed=0.;done=0
    while min(len(c)for c in checks.values())<PROBES:
        begin=tick()
        for l in range(done,done+BLOCK):step(op,l)
        elapsed+=tick()-begin
        done+=BLOCK
        assert done<=131072
        for k,progress in zip(AXES,[done/STEPS,elapsed/SECONDS]):
            if len(checks[k])<PROBES and progress*PROBES>=len(checks[k])+1.-1.e-12:
                with torch.no_grad():
                    y=restore(net(*vd[:-1]),*dev[1:3])
                    s,b,val=metrics(y,dev[3])
                    weights={k:v.clone()for k,v in net.state_dict().items()}
                assert np.isfinite([s,b,val]).all()
                checks[k].append((val,done,elapsed,s,b,weights))
    rows=[];out=[];pub=[]
    for axis,cv in checks.items():
        val,step_id,dt,s,b,w=min(cv,key=lambda z:z[0])
        net.load_state_dict(w)
        name=f"state_{i}_{j}_{axis}.npz"
        sha=save(root/name,**{k:v.cpu().numpy()for k,v in w.items()})
        with torch.no_grad():
            start=tick()
            data=net(*te)
            y=restore(data,*test[1:])
            z=restore(net(*rp),*real[1:])
            seconds=tick()-start
            assert y.isfinite().all()and z.isfinite().all()
            # A request and the negative of every proposal. The physical
            # features have already passed the corresponding test in H341.
            opp=pack(test[0][:128],-test[1][:128],test[2][:128])
            diff=restore(net(*opp),-test[1][:128],test[2][:128])+y[:128]
            assert diff.abs().max()<1.e-7
            out.append(y.cpu().numpy());pub.append(z.cpu().numpy())
            rows.append(dict(seed=seed,method=net.kind,axis=axis,updates=cv[-1][1],seconds=cv[-1][2],
                reviews=len(cv),best_step=step_id,best_sec=dt,params=sum(p.numel()for p in net.parameters()),
                shape=s,raw=b,validation=val,name=name,sha=sha,setup=warm,infer=seconds,neg=float(diff.abs().max())))
    return rows,out,pub


def run(root,home,i):
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    seed=SEEDS[i]
    tr,dev,test,real=load(home)
    mu=tr[0].mean(0)
    st=tr[0].std(0).clamp_min(.02)
    for blob in (tr,dev,test,real):blob[0]=((blob[0]-mu)/st).clamp(-6.,6.)
    args=[pack(*d)for d in (tr,dev,test,real)]
    gen=torch.Generator(device="cuda").manual_seed(seed+1921)
    idx=torch.randint(len(tr[0]),(32768,BATCH),device="cuda",generator=gen)
    order=ar.sha(idx.cpu().numpy().tobytes())
    rows=[];out=[];pub=[]
    for n in range(len(TYPES)):
        j=(i+n)%len(TYPES)
        kind=TYPES[j]
        torch.manual_seed(seed*31+67)
        net=Read(mu.numel(),kind).cuda()
        block,y,z=train(root,i,j,net,args,dev,test,real,idx,seed)
        for line in block:line.update(order=order)
        rows+=block;out+=y;pub+=z
        print(i,kind,*(round(rec["validation"],5)for rec in block),flush=True)
    order=[next(j for j,row in enumerate(rows)if row["method"]==kind and row["axis"]==axis)for axis in AXES for kind in TYPES]
    f=root/f"{i}.npz"
    sha=save(f,pred=np.stack(out)[order],real=np.stack(pub)[order],mu=mu.cpu().numpy(),std=st.cpu().numpy())
    ar.put(f.with_suffix(".json"),dict(files=sha,source=LOCK,rows=[rows[j]for j in order]))
    print("end",i,flush=True)


def seal(root,home):
    rows=[];files={}
    for i in range(8):
        spec=ar.get(root/f"{i}.json")
        assert spec["source"]==LOCK and len(spec["rows"])==len(AXES)*len(TYPES)
        f=f"{i}.npz"
        assert ar.stamp(root/f)==spec["files"]
        assert len({v["order"]for v in spec["rows"]})==1
        files[f]=spec["files"]
        for q in spec["rows"]:
            assert q["reviews"]==PROBES and q["seed"]==SEEDS[i]and ar.stamp(root/q["name"])==q["sha"]
            if q["axis"]=="steps":assert q["updates"]==STEPS
            else:assert q["seconds"]>=SECONDS
        rows+=spec["rows"]
    assert len({q["params"]for q in rows})==1
    table(root/"budget.csv",rows)
    for kind in TYPES:
        print(kind,*[round(np.mean([r["validation"]for r in rows if r["method"]==kind and r["axis"]==a0]),4)for a0 in AXES])
    ar.put(root/"sealed.json",dict(source=LOCK,files=files,ledger=ar.stamp(root/"budget.csv"),
               methods=TYPES,seeds=SEEDS,axes=AXES,steps=STEPS,seconds=SECONDS))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["budget.csv","sealed.json"],"pack342_")


if __name__=="__main__":
    name,path,i=sys.argv[1:]
    assert name==STAGE
    if i=="summary":seal(Path(name),Path(path))
    else:run(Path(name),Path(path),int(i))
