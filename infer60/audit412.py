"""Train-only calibration of probe positions and the coarse unknown response."""
from pathlib import Path
import numpy as np,torch,sys,math
import torch.nn.functional as F
from .registry import ar
from .optics408 import ROOT as DATA
def get(home,key="train"):
    p=home/DATA/"sealed.json"
    import time
    for _ in range(240):
        if p.exists():break
        time.sleep(3)
    r=ar.get(p)
    def fetch(tag):
        rec=r["data"][key+"/"+tag]
        f=p.parent/rec["file"]
        assert ar.stamp(f)==rec["sha"]
        x=np.load(f,allow_pickle=False,mmap_mode="r")
        return torch.from_numpy(x[:4096].astype(np.float32)).cuda()
    return [fetch(tag)for tag in "XPY"]
def run(home):
    x,p,y=get(home)
    assert x.shape[1:]==(256,6)and p.shape[1:]==(256,4)
    assert y.shape[1:]==(25,25,12,2)
    q=p[...,:2]
    pp=2*(q-q.amin((0,1)))/(q.amax((0,1))-q.amin((0,1)))-1
    print("range",p.amin((0,1)).tolist(),p.amax((0,1)).tolist())
    print("angle",torch.unique(p[:50,:,2:].reshape(-1,2),dim=0)[:8].tolist())
    z=y.mean(3)
    z=(z-z.mean((1,2),keepdim=True))/z.std((0,1,2),keepdim=True)
    g=torch.linspace(-.96,.96,25,device="cuda")
    u,v=torch.meshgrid(g,g,indexing="ij")
    d=torch.stack((u,v),-1).reshape(625,2)
    h=x-x.mean(1,keepdim=True)
    h=h/h.std((0,1))
    for T in range(8):
        xyz=pp.flip(2)if T&1 else pp
        xyz=xyz*pp.new_tensor([-1 if T&2 else 1,-1 if T&4 else 1])
        fit=[]
        for i in range(0,len(h),128):
            b=xyz[i:i+128]
            ww=F.softmax(28*(b@d.T-.5*(d**2).sum(1)),dim=2)
            fit.append(ww@z[i:i+128].flatten(1,2))
        a=torch.cat(fit)
        r=(a.flatten(0,1).T@h.flatten(0,1))/(a.std((0,1))[:,None]*len(h)*256)
        print("xy",T,np.round(r.cpu().numpy().reshape(-1),3),flush=True)
    # Check depth direction directly on fields using per-scan background.
    mag=y-y.amin((1,2,3),keepdim=True)
    sx=mag.std((0,1,2))
    print("depth",np.round(sx.cpu().numpy()[:,0],5))
    print("contrast",y.amin((1,2,3)).mean(0),y.amax((1,2,3)).mean(0))
    print("end",flush=True)
if __name__=="__main__":run(Path(sys.argv[1]))
