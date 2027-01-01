"""Learn coarse pressure-to-trace travel time surface on all 2,520 training cases."""
from pathlib import Path
import sys,math,numpy as np,torch
from torch.nn import functional as F
from .registry import ar,save,table
from .mesh303 import tick
from .report69 import archive
from .audit433 import ROOT as VESSEL
from .full430 import ROOT as ORIGINAL
ROOT="geo434a"
LOCK="81ce71623e1d163fe2d374a4a4f4e1f77b0884772e699cb02964fd1ce23ff403"
def load(home,tag="train"):
    f=home/VESSEL/"sealed.json"
    assert ar.stamp(f)==LOCK
    path=(home/ORIGINAL if tag=='train'else f.parent)/(tag+".npz")
    assert ar.stamp(path)==ar.get(f)["files"][tag]["sha"]
    with np.load(path,allow_pickle=False)as z:
        return tuple(torch.from_numpy(z[k]).cuda()for k in ("image","wave"))
def fit(X,Y,lo,hi,ridge):
    a=X.flatten(1).double();a=a-a.mean(0)
    b=Y[:,lo:hi].flatten(1).double();b=b-b.mean(0)
    g=a@a.T
    eye=torch.eye(len(g),device="cuda")
    u=torch.linalg.solve(g+eye*ridge*g.diagonal().mean(),a).T.float()
    coeff=(u@b.float()).T.reshape(hi-lo,1800,128,128).contiguous()
    return coeff
def samples(p):
    # Matched-filter peak of the learned impulse response, separated from tails.
    u=p.flatten(2).permute(0,2,1).contiguous().view(-1,1,1800)
    score=F.avg_pool1d(u.square(),9,1,4)
    power,delay=score[:,:,20:1550].max(-1)
    center=delay+20
    weight=power/score.mean(-1).clamp_min(1.e-14)
    return center.view(-1,128,128),weight.view(-1,128,128)
def regress(delay,weight):
    a=torch.arange(128,device="cuda").double()-63.5
    u,v=torch.meshgrid(a,a,indexing="ij")
    mat=torch.stack((u*0+1.,u,v,(u.square()+v.square())/100),2).view(-1,4)
    rows=[]
    for j,(d,conf)in enumerate(zip(delay,weight)):
        y=d.double().reshape(-1)
        w=conf.double().reshape(-1).clamp(0,120)**2
        for h in range(9):
            proj=mat.T*w[None]
            co=torch.linalg.solve(proj@mat,proj@y.square())
            hat=(mat@co).clamp_min(0.).sqrt()
            err=(hat-y).abs()
            w=conf.double().reshape(-1).clamp(0,120)**1.3/(1+(err/(max(8.,95.*.53**h)))**2)
        slope=co[3]/100.
        rx=-co[1]/(2*slope)
        ry=-co[2]/(2*slope)
        rows.append(torch.cat([co,torch.stack([rx,ry,err.median(),(err<5.).double().mean(),(err<20.).double().mean(),conf.double().median()])]))
    return torch.stack(rows)
def run(root,home,i):
    torch.backends.cuda.matmul.allow_tf32=False
    t=tick()
    X,Y=load(home)
    coef=fit(X,Y,i*4,(i+1)*4,.20)
    delays,weight=samples(coef)
    m=regress(delays,weight)
    print("r",i,np.round(m.cpu().numpy()[::3,:],3),flush=True)
    h=save(root/f"angles{i}.npz",delay=delays.cpu().numpy(),score=weight.cpu().numpy(),param=m.cpu().numpy())
    ar.put(root/f"r{i}.json",dict(sha=h))
    print("end",i,round(tick()-t,3),flush=True)
def summary(root,home):
    rows=[]
    for i in range(8):
        f=root/f"angles{i}.npz"
        assert ar.stamp(f)==ar.get(root/f"r{i}.json")["sha"]
        with np.load(f,allow_pickle=False)as z:rows.extend(z["param"].tolist())
    labels=("A","B","C","D","sx","sy","mad","within5","within20","quality")
    table(root/"fit.csv",[dict(idx=j,**dict(zip(labels,h)))for j,h in enumerate(rows)])
    a=np.array(rows)
    print(np.round(a[::4],2))
    print("med",np.round(np.median(a,0),4))
    ar.put(root/"sealed.json",dict(src=LOCK,files=[ar.stamp(root/f"angles{i}.npz")for i in range(8)]))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["fit.csv","sealed.json"],"pack434_")
if __name__=="__main__":
    root,home,job=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
    assert root.name==ROOT
    if job=="summary":summary(root,home)
    else:run(root,home,int(job))
