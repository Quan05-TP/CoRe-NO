"""Developer checks on simulated conditions. No blind data are accessed."""
from pathlib import Path
from unittest.mock import patch
import sys,time
import numpy as np,torch
from . import matrix as B,bench,registered,predict
from ..h17 import pilot
from ..h15 import fit,formal,kernels,laws
from ..h15.source import norm

def test(root,layout,arms,cap=12.,mode="both"):
    data=bench.data(root,layout,mode=mode)
    x,r=kernels.pooled(data["design"],170)
    with patch.object(B,"FIXED",128):
        for arm in arms:
            m,w,early,record=registered.optim(layout,arm,data,6103,cap,mode)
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
                    vec=predict.switches(model,arm,z,s)
                    assert all(t.isfinite().all()for t in vec.values())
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
        if len(sys.argv)>3:
            for name in B.PLANS:test(Path(sys.argv[1]),name,sys.argv[3:],float(sys.argv[2]))
        else:
            cases=[
                ("both",0,"Rim.Joint Transfer.Joint Dual.Rim Dual.Transfer Adapted.Grounded Adapted.Recurrent Adapted.Voronoi"),
                ("both",1,"Opening.KineticMislinked Pencil.Response Dual.Flow Transfer.Uniform Flow.Joint"),
                ("original",1,"Opening.Kinetic Flow.Free"),
                ("wave",0,"Rim.Joint SHRED"),
                ("flow",1,"Transfer.Joint Adapted.Recurrent")]
            for mode,i,arms in cases:test(Path(sys.argv[1]),B.PLANS[i],arms.split(),float(sys.argv[2]),mode)
