"""Dry run of every registered prediction artifact. Uses simulations only."""
import sys,gc,tempfile,time
from pathlib import Path
import torch,numpy as np
from . import compare as B,supply,run as U,lock,select as D,tournament as T,curvature as C
from ..h21 import calibrate,policy

@torch.no_grad()
def forecast(m,u,arm,data):
    p=B.forecast(m,u).cpu().numpy()
    result=dict(pred=p,early=p,counter=B.forecast(m,u.flip(0)).cpu().numpy())
    U.aux(m,u,arm,result)
    x=torch.cat([a for a,y in data["cal"]])
    q=B.forecast(m,x).cpu().numpy()
    result["cal"]=calibrate.fit(data,q,u.cpu().numpy(),p)
    if arm in U.EXTENDED:result["bound"]=C.fit(data,q,u.cpu().numpy(),p)
    if arm in U.BALANCED:
        vals=result["force"]
        np.testing.assert_allclose(vals[:,21:23]*vals[:,23:24],np.column_stack((
            abs(vals[:,:16].mean(1)),vals[:,:16].std(1))),atol=.00001,rtol=.0001)
    return result

def smoke(sim,cross,device="cpu",names=None):
    torch.set_num_threads(1)
    tic=time.monotonic()
    roster=T.roster(D.CANDIDATES[0])
    if not set((*D.SCREEN,*U.EXTENDED,*U.FIELDS,*U.RADIAL)).issubset(B.NEURAL):
        raise ValueError("coverage")
    if not set(T.BASE).issubset(roster)or len(set(U.cases()))!=16*len(B.NEURAL):
        raise ValueError("tournament")
    assert len(U.FIELDS)==len(set(U.FIELDS))
    with tempfile.TemporaryDirectory()as tmp:
        for mode in B.MODES:
            data=supply.small(sim,cross,mode,device,limit=128)
            x=torch.cat([a for a,y in data["dev"]])[:53]
            for arm in (names or B.NEURAL):
                B.F.seedall(713367)
                m=B.build(arm,mode,data).to(device)
                result=forecast(m,x,arm,data)
                shapes={k:(len(x),*s[1:])for k,s in lock.outputs(arm).items()}
                f=Path(tmp)/(mode+arm+".npz")
                U.npfile(f,result)
                lock.arrays(f,shapes)
                print(mode,arm,round(time.monotonic()-tic,1),flush=True)
                del m,result
            del data
            gc.collect()
    print("complete",len(roster),len(tuple(U.cases())),device,flush=True)

if __name__=="__main__":
    smoke(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],sys.argv[4:]or None)
