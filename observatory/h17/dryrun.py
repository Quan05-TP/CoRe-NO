"""Developer checks on simulated conditions. No blind data are accessed."""
from pathlib import Path
from unittest.mock import patch
import sys,time
import numpy as np,torch
from . import matrix as B,sandbox,credit,pilot,registered,predict
from ..h15 import fit,formal,kernels,laws
from ..h15.source import norm

def test(root,layout,arms,cap=12.):
    data=sandbox.parts(root,layout)
    extra=torch.cat([torch.from_numpy(np.load(f)["hidden"])for f in
        sorted((root/"localtest"/"cavity").glob("*.npz"))]).to("cuda").flatten(1)
    inputs=torch.cat([torch.from_numpy(np.load(f)[layout])for f in
        sorted((root/"localtest"/"cavity").glob("*.npz"))]).to("cuda")
    y=extra.view(-1,5,10,10)[:,-1,3:7,3:7].flatten(1)
    if len(inputs)<768:raise ValueError("at least 768 local cases")
    # Duplicate a batch with reversed ordering and fresh split. No
    # scientific interpretation. Only tests graph execution and storage.
    for j in range(2):
        u=inputs.flip(0)if j else inputs
        v=y.flip(0)if j else y
        for k in ("fit","dev","design","cal"):
            idx=slice(0,512)if k=="fit"else slice(-128,None)
            data[k].append((u[idx],v[idx]))
    data["aux"]={8:extra[:512],9:extra.flip(0)[:512]}
    x,r=kernels.pooled(data["design"],170)
    with patch.object(B,"FIXED",128):
        for arm in arms:
            m,w,early,record=registered.optim(layout,arm,data,6103,cap,"both")
            cal,n,rate=registered.calibrate(m,data,6103)
            sample=dict(weights=formal.tocpu(w),buffers=formal.tocpu(dict(m.named_buffers())))
            model=predict.rebuild(layout,arm,sample)
            out,cost,total=predict.measure(model,cal,x,early)
            model.load_state_dict(w)
            assert all(t.isfinite().all()for t in out.values())
            if B.dense(arm):
                with torch.no_grad():
                    z,s=norm(x)
                    field=predict.decoded(model,z,s)
                    torch.testing.assert_close(field[:,model.central],out["raw"],rtol=.0005,atol=.00006)
            print("OK",layout,arm,record["steps"],len(rate),record["aux"],total,flush=True)
            del m,w,early,model,cal
    v=torch.stack([r,torch.zeros_like(r)],1)
    q=pilot.fit(x[:,:16],r,v,1832,steps=14)
    assert q(x[:,:16]).isfinite().all()
    print("PILOT PASS",layout,flush=True)

if __name__=="__main__":
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        for name in B.PLANS:test(Path(sys.argv[1]),name,sys.argv[3:],float(sys.argv[2]))
