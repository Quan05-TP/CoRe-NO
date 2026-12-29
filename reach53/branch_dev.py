"""Counterfactual audit on reused CUT development data. Not an inference policy."""
import sys
from pathlib import Path
import numpy as np
import torch
from .scale_repeat import SEEDS,verify,d,w,rows,CLOCKS
from .geometry import PRIMARY
from .metrics import loss


@torch.no_grad()
def audit(folder,cut,out,dev):
    torch.set_num_threads(2)
    assert d.archive.stamp(cut/"manifest.json")==d.REF
    data={}
    results=[]
    for k in d.PANELS:
        y=d.archive.load(cut/(k+"Answer.npz"),d.archive.get(cut/"manifest.json")[k]["targets"])["target"]
        x=np.stack([v for v,m in d.packets(cut,k)])
        data[k]=torch.from_numpy(x.reshape(-1,84)).to(dev),y.astype("d")
    for seed in SEEDS:
        doc,_=verify(folder,seed)
        for name in ("Wavelength","RelayPlain","NoProductFocus"):
            st=torch.load(folder/f"{name}{seed}.pt",map_location="cpu",weights_only=True)
            m=w.build(name).eval().to(dev)
            for t in CLOCKS:
                m.load_state_dict(st[t])
                for k,(pub,y) in data.items():
                    p=torch.cat([m(v)[:,0]for v in pub.split(512)]).cpu().numpy().reshape(12,-1,16).astype("d")
                    e=loss(p-y)
                    den=loss(y).sum(0)
                    assert abs(e[:,:,0].sum()/(12*den[0])-doc["rows"][name][t][k]["0"]["spatial"])<1.e-5
                    for j in (0,4,8):
                        v=e[j:j+4,:,:2]
                        a=v[:,:,0]/den[0]
                        b=v[:,:,1]/den[1]
                        idx=np.argmin(a,axis=0)
                        best,al,bl=map(int,[a.sum(1).argmin(),a.reshape(2,2,-1).sum((1,2)).argmin(),
                                a.reshape(2,2,-1).sum((0,2)).argmin()])
                        sel=a.reshape(2,2,-1)
                        results.append(dict(seed=seed,method=name,clock=t,panel=k,gap=PRIMARY[j].gap,
                               **{s:c for s,c in zip(("tightMid","tightPast","wideMid","widePast"),a.sum(1))},
                               best=best,risk=a[best].sum(),full=b[best].sum(),
                               oracle=a.min(0).sum(),oracle_full=b[idx,np.arange(len(y))].sum(),
                               time_oracle=sel[al].min(0).sum(),spacing_oracle=sel[:,bl].min(0).sum(),
                               wide=(idx>=2).mean(),past=(idx%2).mean(),n=len(y)))
        print("opportunity",seed,flush=True)
    rows(out/"opportunity.csv",results)


if __name__=="__main__":audit(*map(Path,sys.argv[1:4]),sys.argv[4] if len(sys.argv)>4 else "cpu")
