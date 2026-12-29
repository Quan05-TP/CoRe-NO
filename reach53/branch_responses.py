"""Generate loss tables for local policy diagnostics, strictly on reused data."""
import sys
from pathlib import Path
import numpy as np
import torch
from .archive import pack,put,stamp,get,load
from .scale_repeat import SEEDS,verify,d,w,CLOCKS
from .metrics import loss
from .geometry import GAPS
from .cut_plan import read
from .sequential import branch,tree

READERS=("Wavelength","RelayPlain","NoProductFocus")


@torch.inference_mode()
def run(root,folder,cut,dev):
    torch.set_num_threads(2)
    assert stamp(cut/"manifest.json")==d.REF
    for k in d.PANELS:
        dest=root/(k+".npz")
        lock=root/(k+".json")
        if lock.exists():
            assert stamp(dest)==get(lock)["hash"]
            continue
        y=load(cut/(k+"Answer.npz"),get(cut/"manifest.json")[k]["targets"])["target"].astype("d")
        x=np.stack([v for v,m in d.packets(cut,k)])
        for a,gap in enumerate(GAPS):
            packet=x[a*4:a*4+4,:,:75].transpose(1,0,2)
            for v in ("space","time"):
                for p in (-1,0,1):branch(packet,gap,v,p)
        pub=torch.from_numpy(x.reshape(-1,84)).to(dev)
        out=np.empty((len(SEEDS),len(READERS),2,3,len(y),4,2),dtype="d")
        weights={}
        den=loss(y)[:,:2]
        for i,seed in enumerate(SEEDS):
            doc,record=verify(folder,seed)
            for u,name in enumerate(READERS):
                weights[str(seed)+name]=record["models"][name]
                st=torch.load(folder/f"{name}{seed}.pt",map_location="cpu",weights_only=True)
                m=w.build(name).eval().to(dev)
                for j,t in enumerate(CLOCKS):
                    m.load_state_dict(st[t])
                    p=torch.cat([m(v)[:,0]for v in pub.split(512)]).cpu().numpy().reshape(12,-1,16).astype("d")
                    e=loss(p-y)
                    assert abs(e[:,:,0].sum()/(12*den[:,0].sum())-doc["rows"][name][t][k]["0"]["spatial"])<1.e-5
                    out[i,u,j]=e[:,:,:2].reshape(3,4,len(y),2).transpose(0,2,1,3)
        sig=pack(dest,cost=out,den=den)
        put(lock,dict(hash=sig,seeds=SEEDS,models=READERS,dataset=d.REF,ticks=CLOCKS,weights=weights))
        print("done",k,len(y),sig,flush=True)


if __name__=="__main__":run(*map(Path,sys.argv[1:4]),sys.argv[4] if len(sys.argv)>4 else "cuda")
