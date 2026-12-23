"""Paired sensitivity of the hidden endpoint to a purely numerical change.

All paths have the same pressure, velocities, impedances and nominal
cadence. No public field archive enters this experiment.
"""
from . import transverse as T,chambers
from ..h15 import riemann
from pathlib import Path
import math,sys,time,json
import numpy as np
import torch

def old(p,u,v,z,dt,kind,flip):
    pair=[p,u,v]
    for dim in ((2,1)if flip else(1,2)):
        pair[0],pair[dim]=riemann.reference(pair[0],pair[dim],z,dim,dt,kind=="sides")
    return tuple(pair)

def parameters(n,delta,rho):
    sub=math.ceil(n*delta*math.sqrt(math.e)/.83)
    dt=n*delta/(2*sub)
    if float((dt*2/rho.sqrt()).max())>=.84:raise ValueError("CFL")
    return sub,dt

def series(p,rho,kind,delta,sim,cut=50):
    n=p.size(1)
    sub,dt=parameters(n,delta,rho)
    z=2*rho.sqrt()
    q=(p,torch.zeros_like(p),torch.zeros_like(p))
    series=[]
    for i in range((cut+3)*sub):
        if sim=="source":q=old(*q,z,dt,kind,i%2)
        if sim=="ghost":q=T.split(*q,z,dt,kind,False,i%2)
        if sim=="normal":q=T.split(*q,z,dt,kind,True,i%2)
        if sim=="joint":q=T.joint(*q,z,dt,kind,True)
        if (i+1)%sub==0 and (i+1)//sub>=cut-4:
            series.append(q[0].reshape(len(p),20,n//20,20,n//20).mean((2,4)))
    ans=torch.stack(series,1)
    if not torch.isfinite(ans).all():raise ValueError("unstable")
    return ans

def summary(x,y):
    norm=lambda a:a.square().mean().sqrt()
    def cos(a,b):return (a*b).mean()/(norm(a)*norm(b)).clamp_min(1.e-14)
    t=x[:,1:-1]
    d=y[:,1:-1]
    u=y[:,:-2]
    v=y[:,2:]
    return {k:float(z)for k,z in dict(relative=norm(t-d)/norm(d).clamp_min(1.e-12),
            ratio=norm(t)/norm(d).clamp_min(1.e-12),cos=cos(t,d),earlier=cos(t,u),
            later=cos(t,v),energy=norm(d)).items()}

def compare(a,b):
    r={}
    for name,take in (("deep",slice(8,12)),("interior",slice(5,15)),("whole",slice(0,20))):
        x,y=a[:,:,take,take],b[:,:,take,take]
        r[name]=summary(x,y)
        r[name+"Change"]=summary(x.diff(dim=1),y.diff(dim=1))
    return r

def experiment(out,n,bs,seeds,device="cpu"):
    torch.set_num_threads(1)
    t=time.monotonic()
    for seed in seeds:
        p,rho,k=chambers.geometry(n,bs,seed,device,True)
        for key,ix,kind in (("channels",slice(bs-bs//2,None),"duct"),("mixed",slice(0,bs-bs//2),"sides")):
            rows={}
            for method in ("joint","normal","ghost","source"):
                rows[method]=series(p[ix],rho[ix],kind,2./101,method)
                print(seed,key,method,round(time.monotonic()-t,3),flush=True)
            path=out/f"{n}.{bs}.{seed}.{key}.npz"
            np.savez_compressed(path,**{name:u.cpu().numpy()for name,u in rows.items()})

def collect(folder,out):
    sets={}
    for f in sorted(folder.glob("*.npz")):
        n,bs,seed,k,_=f.name.split(".")
        with np.load(f)as data:
            for arm,d in data.items():sets.setdefault(n+"_"+k,{}).setdefault(arm,[]).append(torch.from_numpy(d))
    results={}
    for test,t in sets.items():
        q={k:torch.cat(d,0).double() for k,d in t.items()}
        pairs=[("source","joint"),("normal","joint"),("ghost","normal"),("source","ghost")]
        results[test]=dict(n=len(q["joint"]),cases={a+"-"+b:compare(q[a],q[b])for a,b in pairs})
    out.write_text(json.dumps(results,indent=2,sort_keys=True)+"\n")
    return results

if __name__=="__main__":
    root=Path(sys.argv[1])
    root.mkdir(exist_ok=True,parents=True)
    if len(sys.argv)==3:collect(root,Path(sys.argv[2]))
    else:experiment(root,int(sys.argv[2]),int(sys.argv[3]),map(int,sys.argv[4:]))
