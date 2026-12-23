"""Separate errors in signed forecasts, coherence and conditional field moments."""
import sys
from pathlib import Path
import numpy as np
import torch
from . import joint as J,stream as S
from ..h15.ranges import read,write,sha
from ..h18.causal import band_map
from ..h19 import convection

def history(h19,h16,root):
    scans={}
    for k in ("Wave-Layer","Wave-Gauss"):
        z=np.stack([read(h19/k/"training"/f"{i}.npz")["scalar"][-7:,5:15,5:15]for i in range(128)])
        scans[k]=np.diff(z,axis=1)
    heat=[]
    for i in range(8):
        convection.heating(root,h16,i)
        ref=root/"Forced"/"reference"/f"{i}.npz"
        ledger=root/"Forced"/"proof"/f"{i}.json"
        import json
        verify=json.loads(ledger.read_bytes())
        old=json.loads((h16/"proof"/"train"/f"therm{i:02d}.json").read_bytes())
        if old["drivers"]!=verify["drivers"] or sha(ref.read_bytes())!=verify["response"]:
            raise ValueError("repeated historical forcing mismatch")
        heat.append(read(ref)["delta"])
    scans["heating"]=np.concatenate(heat)
    result={k:v[:,[0,2,3,4,5]].reshape(-1,500) for k,v in scans.items()}
    data=read(h19/"development"/"Twelve.npz")
    for k,v in result.items():
        if not np.array_equal(v[:,J.geometry()[1].numpy()],data[k][:,75:]):raise ValueError("target")
    return result

def core(f):return f[:,0,-1,3:7,3:7].reshape(len(f),16)

def moments(f,amp):
    x=torch.as_tensor(f,dtype=torch.double).view(len(f),-1,5,100)
    u=J.normalize(x,torch.as_tensor(amp,dtype=torch.double).view(-1,1))
    a,b=J.gram(u,J.geometry()[0].double())
    return a.numpy().reshape(len(f),4,5,5,2),b.numpy().reshape(len(f),30,30)

def contrast(p,y):
    # Signed error, amplitude and support. Compare to predicting zero.
    u=(y*y).sum()
    v=(p*p).sum()
    w=(p*y).sum()
    return dict(ratio=float(v/max(u,1.e-36)),alignment=float(w/max((u*v)**.5,1.e-36)),
                gain=float((2*w-v)/max(u,1.e-36)),truth=float(u/len(y)))

def test(factors,truth,amp):
    x=factors.astype("f8").reshape(len(truth),-1,5,10,10)
    y=truth.astype("f8").reshape(len(x),1,5,10,10)
    a,b=moments(y,amp)
    rates={}
    for label,w in (("product",x[:,:1]),("second",x)):
        u,v=moments(w,amp)
        for i,j in ((0,1),(0,2),(0,3),(0,4),(2,4)):
            # Real and imaginary components have a joint sign convention.
            rates[f"{label}_depth{i+1}to{j+1}"]=contrast(u[:,:,i,j],a[:,:,i,j])
        for name,t,s in (("all",np.s_[:],np.s_[:]),("old_new",np.s_[:10],np.s_[20:]),
                  ("change",np.s_[10:20],np.s_[20:])):
            rates[f"{label}_{name}"]=contrast(v[:,t,s],b[:,t,s])
        # Frequencies are in flattened index order restricted to i+j<=3.
        idx=np.array([i+j for i in range(10)for j in range(10)if i+j<=3])
        coarse=idx<=1
        for side,which in (("low_high",coarse),("high_low",~coarse)):
            def sub(k):return k[:,:10,20:][:,which][:,:,~which]
            rates[f"{label}_{side}"]=contrast(sub(v),sub(b))
    rates["core"]=contrast(core(x),core(y))
    rates["inner"]=contrast(x[:,0,-1,3:7,3:7],y[:,0,-1,3:7,3:7])
    rates["outer"]=contrast(x[:,0,-1,0,:],y[:,0,-1,0,:])
    basis,masks=band_map(10)
    for j,m in enumerate(masks):
        def select(h):return h[:,0,-1].reshape(-1,100)@basis[:,m]
        rates["band"+str(j)]=contrast(select(x),select(y))
    return rates

@torch.no_grad()
def decode(m,x,mask,device="cuda",bs=80):
    obs=torch.as_tensor(np.where(mask,x,np.nan),device=device)
    present=torch.as_tensor(mask,device=device)
    rows=[m.predict(a,q)for a,q in zip(obs.split(bs),present.split(bs))]
    return tuple(torch.cat(z).cpu().numpy() for z in zip(*rows))

if __name__=="__main__":
    out=Path(sys.argv[1])
    d=history(Path(sys.argv[2]),Path(sys.argv[3]),out)
    from ..h15.ranges import npfile
    npfile(out/"historical.npz",**d)
    print({k:list(v.shape)for k,v in d.items()},sha((out/"historical.npz").read_bytes()))
