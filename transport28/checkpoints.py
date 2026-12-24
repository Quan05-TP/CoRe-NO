"""On generated input only, exercise full training and transfer interfaces."""
from pathlib import Path
import gc,sys
import numpy as np
import torch
from . import deploy as D, execute as E, audit, closure as F
A,C,T=D.A,D.C,D.T


def probe(parts=None,device="cpu"):
    torch.set_num_threads(1)
    torch.manual_seed(179084)
    mode=A.MODE
    z=[torch.randn(72,4,235,device=device)*.055 for _ in range(3)]
    z[-1][:,:,:75]+=.5
    x=torch.cat([v[:32,0,:75]for v in z]).contiguous()
    base=torch.cat([v.flatten(0,1) for v in z])
    cal=base[:,:75].contiguous()
    obs=(x,C.diagnose(x,mode),"test")
    ref=(cal,C.diagnose(cal,mode),C.core(base[:,75:]),"fake")
    for a in parts or A.ADDED:
        gc.collect()
        torch.manual_seed(583231)
        model,loss=E.create(mode,a,z)
        model.to(device)
        model.train()
        p,r=model(base[:,:75])
        l=loss(p,base[:,75:]*40.,r,model)
        l.backward()
        assert torch.isfinite(l)
        for par in model.parameters():
            assert par.grad is None or torch.isfinite(par.grad).all()
        model.eval()
        with torch.no_grad():
            saved=model.state_dict()
            for k in saved:
                assert torch.isfinite(saved[k]).all()
            new,_=E.create(mode,a,None)
            new.load_state_dict(saved,strict=True)
            new.to(device).eval()
            target=model(x)[0]
            copy=new(x)[0]
            torch.testing.assert_close(target,copy,rtol=3.e-4,atol=1.e-5)
            exact=new.double()
            probe=x.double()
            pred=exact(probe)[0]
            torch.testing.assert_close(exact(probe*.3+1.75)[0],pred*.3,
                                       rtol=1.e-5,atol=3.e-7)
            torch.testing.assert_close(exact(probe[:1])[0],pred[:1],rtol=1.e-5,atol=3.e-7)
            const=exact(torch.full_like(probe[:2],.125))[0]
            assert not bool(const.any())
            T.sanity(model,z)
            fields,times=D.predict(model,a,obs,ref,device)
            assert fields["detail"].shape==(len(x),80)
            assert fields["confidence"].shape==(len(x),5)
            assert np.isfinite(fields["chance"]).all() and len(times["raw_rate"])==5
            assert np.min(fields["detail"][:,72:76])>-1.e-10
            if a==A.PRIMARY:
                audit.check_projection(fields)
            print("probe",a,round(float(l),3),list(fields),flush=True)
        del new,model,exact


if __name__=="__main__":
    probe(sys.argv[1:] or None)
