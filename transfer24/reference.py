"""Traditional estimators on the same 75 readings on CPU.

These are additional conventional reference points. They have the same
source trajectories but need not use the whole inverse library or spend
its compute. Their comparison alone cannot establish budget superiority.
"""
from pathlib import Path
import sys,time,json
import numpy as np
from . import sets, receipts as R
F,B = R.F,sets.B
METHODS = ("Trace","TraceJ0","Ridge","Nystrom","FullAKR","Bounded")


def trained(root,mode):
    import torch
    x = {}
    for fold in ("dev","fit"):
        d = sets.study(root,mode,fold)
        x[fold] = []
        for key in sets.KEYS:
            a = torch.from_numpy(np.ascontiguousarray(d[key])).float()
            x[fold].append((a[:,:75],a[:,75:]))
    return x


def run(root,mode):
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    from observatory.h15 import kernels as K
    from observatory.h17 import bounded
    # Inject the exact H22 geometry as a new dataset-local name only in
    # this process. Older named plans may have an incompatible ordering.
    query = "Transfer24_"+mode
    K.pack.plans.MENU[query] = B.geometry(mode)[0].copy()
    if not np.array_equal(B.geometry(mode)[0],K.pack.layout(query)[:,:3]):
        raise ValueError("array mismatch")
    # No GPU streams, hidden metadata or dependence across test examples.
    base = root/"comparators"/mode/"prior"
    base.mkdir(parents=True,exist_ok=True)
    t = time.process_time()
    data = trained(root,mode)
    elapsed = time.process_time()-t
    x = torch.as_tensor(F.inputs(root,mode,R.INPUT)).float()
    for k in METHODS:
        f = base/(k+".npz")
        if not f.exists():
            torch.manual_seed(2847889)
            t = time.process_time()
            with torch.no_grad():
                if k=="Bounded":
                    p = bounded.predict(query,data["fit"],data["dev"],x)
                elif k.startswith("Trace"):
                    p = torch.cat([K.predict(query,data,y,[k])[k]for y in x.split(192)])
                else:
                    p = K.predict(query,data,x,[k])[k]
            duration = time.process_time()-t
            if p.shape!=(len(x),16) or not torch.isfinite(p).all():
                raise FloatingPointError(k)
            temp = f.with_suffix(".part.npz")
            np.savez(temp,prediction=p.numpy(),source=F.P.digest(x.numpy()),layout=mode,
                     reader=k,seconds=duration,load=elapsed)
            temp.replace(f)
            del p
        with np.load(f,allow_pickle=False)as z:
            if str(z["reader"])!=k or str(z["layout"])!=mode or str(z["source"])!=F.P.digest(x.numpy()):
                raise ValueError("identity")
            print(mode,k,F.sha(f),float(z["seconds"]),flush=True)


if __name__=="__main__":
    run(Path(sys.argv[1]),sys.argv[2])
