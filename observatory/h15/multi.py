"""Ablate channel allocation at equal cost. Link vector parity to reflection."""
from pathlib import Path
import numpy as np
import sys,time,torch,json
from . import plans,paired,source,readers
from . import fit
from .orbit import Orbit,tables
from .source import rms

def layouts():
    scalar=paired.PLANS
    base=plans.grid(plans.cross,[0,1])
    def field(p,c=0):
        return np.column_stack((p,np.broadcast_to(c,len(p))))
    result={}
    def add(name,*pts):
        allpts=np.vstack([field(base),*pts,field(plans.grid(paired.fresh,[0,2,4,6,8]))])
        seq=dict.fromkeys(tuple(p)for p in allpts)
        a=np.array(list(seq)[:75])
        if len(a)!=75:raise ValueError("layout")
        result[name]=a
    for name in ("Thermal1Now","Thermal2Now","Edge1","Normal1Retarded","Plates0","Normal2Retarded"):
        add(name,field(paired.MENU[name]))
    for c in (1,2):
        name="U"if c==1 else"W"
        for st,t in [("Close",[0,1,2,3,4]),("Six",[0,2,4,6,8])]:
            p=plans.grid(plans.top,t)
            add(name+st,np.stack((field(p),field(p,c)),1).reshape(-1,4))
            a=plans.grid(plans.cross,t)
            component=np.where(np.isin(a[:,0],[4,15]),1,2)
            add("Inward"+st,np.stack((field(a),field(a,component)),1).reshape(-1,4))
        early=plans.grid(plans.cross,[16,24,32,40])
        add(name+"Echo",field(early),field(plans.grid(plans.cross,[0,4,8]),c))
    p=plans.grid(plans.top,[0,2,4])
    add("Joint",np.stack([field(p,i)for i in (0,1,2)],1).reshape(-1,4))
    add("Drift",field(plans.grid(plans.top,[2,4,6])),
        field(plans.grid(plans.top,[0,4]),1),field(plans.grid(plans.top,[0,4]),2))
    return result

MENU=layouts()
NAMES=tuple(MENU)

def index(plan):
    s=len(paired.SITES)
    n=len(paired.LAGS)*s
    i=[np.where((paired.SITES==[a,b]).all(1))[0].item()+
         (s*paired.LAGS.index(-t) if c==0 else n+(-t*2+c-1)*s)for a,b,t,c in plan]
    return np.array(i)

def samples(root,name):
    if name=="wave":return root/"transport",128
    if name=="flow":return root/"thermalV",48
    raise ValueError(name)

def load(root,name,picks,device="cuda"):
    if name.startswith("old"):
        with np.load(root/"wide"/(name+".npz"))as a,np.load(root/"vel"/(name+".npz"))as b:
            if not np.array_equal(a["group"],b["group"]):raise ValueError("alignment")
            z=np.column_stack([a["x"].reshape(len(a["x"]),-1),b["velocity"].reshape(len(a["x"]),-1)])
            return [torch.as_tensor(t,device=device)for t in (z[:,picks],a["y"])]
    folder,n=samples(root,name)
    capacity=8*n*512
    dst=np.empty((capacity,*picks.shape),dtype="f4")
    resp=np.empty((capacity,16),dtype="f4")
    pos=0
    part=[]
    for j in range(n):
        for slot in range(8):
            f=folder/f"s{slot:02d}.{j:04}.npz"
            if not f.exists():
                for _ in range(420):
                    if f.exists():break
                    time.sleep(1.)
            with np.load(f) as a:
                z=np.column_stack([a["x"].reshape(512,-1),a["velocity"].reshape(512,-1)])
                dst[pos:pos+512]=z[:,picks]
                resp[pos:pos+512]=a["y"]
                part.extend([j%16]*512)
                pos+=512
    v=torch.as_tensor(dst,device=device)
    y=torch.as_tensor(resp,device=device)
    return v,y,torch.as_tensor(part,device=device)

def normalize(z,plan):
    values=z.clone()
    total=torch.zeros_like(z[:,:1])
    for c in (0,1,2):
        idx=np.where(plan[:,3]==c)[0]
        if not len(idx):continue
        a=z[:,idx]
        centered=a-a.mean(1,keepdims=True) if c==0 else a
        s=rms(centered)
        if c==0:total=s
        values[:,idx]=centered/s
    return values,total


def parity(plan):
    # Scalar pressure is even. Velocity changes sign under reflection
    # of the corresponding coordinate. Thermal inversion is an alternative.
    signs=np.array([[1,1,1],[1,-1,1],[1,1,-1],[1,-1,-1]])
    return signs[:,plan[:,3]]

def padded(plan):
    # Each typed record occupies its own channel in the orbit table.
    q=plan[:,:3].copy()
    q[:,2]-=plan[:,3]*64
    return q

def make(name,kind):
    from . import fields,orbit
    plan=MENU[name]
    p=padded(plan)
    if kind=="Lattice":
        model=fields.Lattice(p)
    elif kind in ("Sym","Thermal"):
        model=orbit.Orbit(p,kind)
    else:return readers.Competitor(kind,p)
    f=torch.as_tensor(parity(plan),device=model.mat.device)
    model.mat.mul_(f.T[:,:,None].expand(-1,-1,model.mat.shape[1]//4).reshape(model.mat.shape))
    return model

def jobs(root,slot,stage):
    torch.set_num_threads(1)
    stream=torch.cuda.Stream()
    with torch.cuda.stream(stream):
        _jobs(root,slot,stage)

def _jobs(root,slot,stage):
    start=time.monotonic()
    target=root/stage
    target.mkdir(exist_ok=True)
    names=NAMES[slot::8]
    print("begin",names,flush=True)
    picks=np.stack([index(MENU[n])for n in names])
    tasks={n:load(root,n,picks)for n in ("wave","oldAcoustic","oldDev","oldRB","flow")}
    print("ready",time.monotonic()-start,flush=True)
    for arm in ("Sym","Lattice","MLP","Thermal"):
        for j,name in enumerate(names):
            f=target/(name+"_"+arm+".json")
            if f.exists():continue
            t,v,test=[],[],{}
            for task,pack in tasks.items():
                z,sd=normalize(pack[0][:,j],MENU[name])
                # The common reader removes a single offset. All velocity
                # contrasts are presented with the same provisional scale.
                x=z*sd
                y=pack[1]
                if len(pack)==3:
                    part=pack[2]
                    t.append((x[part>=3],y[part>=3]))
                    v.append((x[part==0][:4096],y[part==0][:4096]))
                    test[task]=(x[part==2],y[part==2])
                elif x.isfinite().all():test[task]=(x,y)
            seed=661
            fit.seedall(seed)
            begin=time.monotonic()
            model=make(name,arm).cuda()
            r,weights,_=fit.train(model,t,v,seed,arm,cap=36.,base=fit.elapsed(begin),limit=100000,batch=256)
            r["diagnostics"]=fit.diagnostics(model,test)
            r["layout"]=name
            f.write_text(json.dumps(r,allow_nan=False))
            torch.save(weights,f.with_suffix(".pt"))
            print(name,arm,r["chosen"],{k:round(a[0],3)for k,a in r["diagnostics"].items()},flush=True)
    print("MULTI COMPLETE",slot,flush=True)
if __name__=="__main__":jobs(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3])
