"""Shared train-only calibrated features for every matched vessel decoder."""
from pathlib import Path
import sys,math,torch,numpy as np
from . import geo434 as g,locus435 as a,iter436 as it,smooth437 as s,resolvent438 as r,estimate439 as e
from .mesh303 import tick
from .registry import ar,save,table
from .report69 import archive
ROOT="bank441a"
LEVELS=(.006,.05,.35)
def directional(B):
    # Score of e_i and the finite contrast (e_i - e_j)/sqrt(2).
    # Use reflected neighbors on the edge, never periodic connections.
    u=torch.arange(128,device=B.device)
    x,y=torch.meshgrid(u,u,indexing="ij")
    row=(128*x+y).flatten()
    def mirror(p):return 127-(127-p.abs()).abs()
    diag=B.diagonal()
    score=[1-diag]
    for k in (1,4,12):
        for dx,dy in ((0,1),(1,0),(1,1),(1,-1)):
            col=(128*mirror(x+dx*k)+mirror(y+dy*k)).flatten()
            v=1.-.5*(diag[row]+diag[col]-B[row,col]-B[col,row])
            score.append(torch.where(row==col,1.-diag,v))
    out=torch.stack(score)
    assert out.min()>-.001 and out.max()<1.001
    return out.clamp(0.,1.)
def config(home):
    path=home/e.ROOT/"sealed.json"
    meta=ar.get(path)
    assert meta["source"]==ar.stamp(home/r.ROOT/"sealed.json")and meta["history"]==ar.stamp(home/it.ROOT/"sealed.json")
    return meta
class Prepare:
    def __init__(self,home):
        meta=config(home)
        self.pick=ref=meta["pick"]
        self.alt=fista=meta["fista"]
        self.m=r.Joint(home,ref["kind"],int(ref["mode"]))
        self.B={rho:self.m.matrix(rho) for rho in dict.fromkeys((*LEVELS,ref["rho"]))}
        self.static=directional(self.B[LEVELS[1]])
        self.G=self.m.G.float().contiguous()
        self.m.G=None
        self.early=it.Map(home,int(fista["kind"]))
        self.direct=it.Map(home,0)
        self.clocks={}
        # Validate the normal equation closure on held-out directions without labels.
        q=torch.randn(12,16384,device="cuda",generator=torch.Generator(device="cuda").manual_seed(1127))
        for rho,B in self.B.items():
            err=((q@B)@self.G+rho*(q@B-q)).norm()/(rho*q.norm())
            assert err<.004,(rho,float(err))
    @torch.no_grad()
    def process(self,y):
        t=tick()
        bp=[];fwd=[]
        for q in y.split(24):
            back=self.direct.rhs(q)
            # Raw calibrated backprojection and dispersion over receivers.
            bp.append(torch.stack([back.sum(1),back.std(1)],1))
            steps=int(self.alt["step"]if "step"in self.alt else self.alt["iterations"])
            path=dict((j,z)for j,z,_ in self.early.solve(q,(1,32,128,steps),float(self.alt["alpha"])))
            fwd.append(torch.stack([path[j] for j in (1,32,128,steps)],1))
        t0=tick()
        b=self.m.rhs(y)
        res=torch.stack([b@self.B[rho]/rho for rho in LEVELS],1)
        rho=self.pick["rho"]
        steps=self.pick["iterations"]
        path=dict(r.admm(self.B[rho],b,rho,self.pick["shrink"],(1,8,32,steps)))
        admm=torch.stack([path[j]for j in (1,8,32,steps)],1)
        seed=admm[:,-1]
        mf=b-seed@self.G
        # Candidate corrections from the same normal defect at three scales.
        hints=torch.stack([mf@self.B[z]/z for z in LEVELS],1)
        t1=tick()
        self.clocks=dict(n=len(y),history=t0-t,resolvent=t1-t0)
        features=torch.cat([torch.cat(bp),torch.cat(fwd),res,admm,hints,mf[:,None]],1)
        assert features.shape==(len(y),17,16384)
        return features
def run(root,home,i):
    t=tick()
    torch.backends.cuda.matmul.allow_tf32=False
    x,y=g.load(home)
    val,vy=g.load(home,"val")
    data=torch.cat([y,vy])
    ids=torch.arange(i,len(data),8,device="cuda")
    z=Prepare(home)
    init=tick()-t
    print("ready",i,round(init,3),flush=True)
    result=z.process(data[ids])
    sha=save(root/f"part{i}.npz",ids=ids.cpu().numpy(),features=result.cpu().numpy())
    matrices={}
    if i<3:
        B=z.B[LEVELS[i]]
        f=root/f"B{i}.npz"
        matrices[f.name]=save(f,B=B.cpu().numpy())
    if i==3:matrices["G.npz"]=save(root/"G.npz",G=z.G.cpu().numpy())
    if i==4:matrices["stat.npz"]=save(root/"stat.npz",stat=z.static.cpu().numpy())
    ar.put(root/f"r{i}.json",dict(matrices=matrices,features=sha,setup=init,info=z.clocks))
    print("end",i,sha[:7],round(tick()-t,2),flush=True)
def summary(root,home):
    records=[ar.get(root/f"r{i}.json")for i in range(8)]
    stats={k:v for u in records for k,v in u["matrices"].items()}
    assert len(stats)==5
    for name,sha in stats.items():assert ar.stamp(root/name)==sha
    seen=set()
    totals=np.zeros((2,17))
    with np.load(home/g.VESSEL/"val.npz",allow_pickle=False)as z:val=z["image"].reshape(-1,16384)
    errs=[]
    for i,q in enumerate(records):
        f=root/f"part{i}.npz"
        assert ar.stamp(f)==q["features"]
        with np.load(f,allow_pickle=False)as z:idx=z["ids"];feat=z["features"]
        assert not (set(idx)&seen)
        seen.update(idx)
        t=feat[idx<2520]
        totals[0]+=t.sum((0,2),dtype=np.float64)
        totals[1]+=np.square(t).sum((0,2),dtype=np.float64)
        y=val[idx[idx>=2520]-2520]
        err=np.linalg.norm(feat[idx>=2520]-y[:,None],axis=2)/np.linalg.norm(y,axis=1,keepdims=True)
        errs.append(err)
    assert seen==set(range(2520+len(val)))
    mu,var=totals/(2520*16384)
    sd=np.sqrt(np.maximum(var-mu**2,1.e-10))
    err=np.concatenate(errs).mean(0)
    meta=config(home)
    assert abs(err[12]-meta["pick"]["error"])<.002
    assert abs(err[5]-float(meta["fista"]["rel"]))<.002
    print("relative",np.round(err,5),flush=True)
    table(root/"validation.csv",[dict(feature=i,relative=err[i],mean=mu[i],std=sd[i])for i in range(17)])
    ar.put(root/"sealed.json",dict(source=ar.stamp(home/e.ROOT/"sealed.json"),files=stats,records=records,
                  mean=mu.tolist(),std=sd.tolist(),n=len(seen),val=err.tolist()))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["validation.csv","sealed.json"],"pack441_")
if __name__=="__main__":
    root,home,job=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
    assert root.name==ROOT
    if job=="summary":summary(root,home)
    else:run(root,home,int(job))
