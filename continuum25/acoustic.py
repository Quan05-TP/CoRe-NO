"""Historical non-neural candidate on both public and intervention histories."""
from pathlib import Path
import time,sys,json
import numpy as np
from . import handoff as H,material as E
I=H.I


def predict(x,mode,j0):
    from observatory.h15 import pack,trace
    name="H25_"+mode
    g=I.sites()[I.arrays()[mode]]
    pack.plans.MENU[name]=g.copy()
    assert np.array_equal(g,pack.layout(name)[:,:3])
    # Reproduce the two-stage normalization of h15.kernels.predict in
    # FP32 before passing the standardized row into h15.trace.predict.
    z=np.array(x,copy=True,order="C",dtype=np.float32)
    z-=z.mean(1,keepdims=True)
    t=np.maximum((z*z).mean(1,keepdims=True),1.e-16)**.5
    u=z/t
    out=[]
    for i in range(0,len(z),144):
        r=trace.predict(u[i:i+144],name,stable=j0).astype("f4")
        out.append(r*t[i:i+144])
    return np.concatenate(out)


def run(x,mode,folder):
    for arm in ("Trace","TraceJ0"):
        f=folder/(mode+"_"+arm+".npz")
        stamp=I.tag(x)
        if not f.exists():
            start=time.process_time()
            v=predict(x.copy(),mode,arm=="TraceJ0")
            cost=time.process_time()-start
            assert np.isfinite(v).all()
            H.dump(f,mode=mode,arm=arm,seconds=cost,input=stamp,output=v)
        with np.load(f,allow_pickle=False)as z:
            assert str(z["input"])==stamp and str(z["arm"])==arm and str(z["mode"])==mode
            assert z["output"].shape==(len(x),16)and np.isfinite(z["output"]).all()
            print(mode,arm,len(x),H.checksum(f),float(z["seconds"]),flush=True)


def test():
    import torch
    from observatory.h15 import kernels as K
    for m in H.MODES:
        rng=np.random.default_rng(663)
        x=rng.normal(size=(157,75)).astype("f4")*.018
        x[:80]+=.5
        for arm in ("Trace","TraceJ0"):
            y=predict(x.copy(),m,arm=="TraceJ0")
            row=torch.tensor(x)
            data={"fit":[],"dev":[(row,row[:,:16])]}
            z=K.predict("H25_"+m,data,row,[arm])[arm].numpy()
            np.testing.assert_allclose(y,z,rtol=2.e-4,atol=2.e-6)
            print(m,arm,np.max(abs(y-z)))


if __name__=="__main__":
    if sys.argv[1]=="test":
        test()
    else:
        base=Path(sys.argv[1])
        for m in H.MODES:
            if len(sys.argv)==2:
                a=H.join(base,m,E.EXTRA)
            else:
                a=E.inputs(base,Path(sys.argv[2]),m,sys.argv[3])
            run(a,m,base/("analytic"+str(len(a))))
