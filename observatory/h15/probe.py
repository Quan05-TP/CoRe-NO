"""Development-only measurements of interpolation vs information transfer."""
from pathlib import Path
import sys,torch,json,time
import numpy as np
from . import plans,source
from .source import read,norm,rms

def design(z,ctx):
    z,sd=norm(z)
    if ctx=="diff":
        a=z[:,:8]-z[:,8:16]
        sd=sd*rms(a).clamp(.04)
        z=z/rms(a).clamp(.04)
    return z,sd

def score(p,y):
    den=rms(y).mean()
    err=rms(y-p).mean()
    num=(p*y).sum()
    proj=num/p.square().sum().clamp_min(1.e-16)
    return torch.stack((100*(1-err/den),num/(p.norm()*y.norm()+1.e-16),
                        p.norm()/y.norm(),proj,100*(1-rms(y-p*proj).mean()/den)))

def stats(root,pilot=True):
    device="cpu" if pilot else "cuda"
    torch.set_num_threads(1)
    started=time.monotonic()
    sets={n:source.load(root,n,"fit",device,pilot)for n in source.FAMILIES}
    valid={n:source.load(root,n,"dev",device,pilot) for n in
           (*source.FAMILIES,"oldAcoustic","oldRB","valRB")
           if n in source.FAMILIES or (root/"dev"/(n+".npz")).exists()}
    dest=root/("pilot.json"if pilot else "probe.json")
    scores={}
    for i,plan in enumerate(plans.NAMES):
        index=torch.as_tensor(plans.INDEX[i],device=device)
        rows={}
        for ctx in ("norm","diff"):
            pairs={}
            for n,(x,y)in sets.items():
                z,sd=design(read(x,index),ctx)
                u=(z.double().T@torch.cat([z,y/sd],1).double())/len(z)
                pairs[n]=u
            pairs["both"]=.5*(pairs["wave"]+pairs["flow"])
            for name,gram in pairs.items():
                g=gram[:,:75]
                ridge=torch.eye(75,device=device)*g.diagonal().mean()*.006
                law=torch.linalg.solve(g+ridge,gram[:,75:]).float()
                for target,(x,y)in valid.items():
                    z,sd=design(read(x,index),ctx)
                    if not z.isfinite().all():continue
                    p=z@law*sd
                    rows["/".join((ctx,name,target))]=score(p,y)
        scores[plan]={k:v.cpu().tolist()for k,v in rows.items()}
    dest.write_text(json.dumps(scores,allow_nan=False))
    print("done",time.monotonic()-started)
    for k in scores["FourClose"]:
        if not k.startswith("norm"):continue
        best=sorted([(z[k][0],name,z[k])for name,z in scores.items()if k in z],reverse=True)
        print(k,best[0][1],np.round(best[0][2],4),"FourClose",np.round(scores["FourClose"][k],4))

if __name__=="__main__":
    stats(Path(sys.argv[1]),"--full"not in sys.argv)
