"""Grid and inherited model self-checks."""
import sys
from pathlib import Path
import numpy as np,torch
from reach53.budget import configure
from . import layout74 as l,adapt74 as e,book70 as b


@torch.no_grad()
def main(home):
    configure()
    torch.manual_seed(742022)
    anchor=b.replay.old_model(home,0,"SelfScale","fixed","cuda")
    assert anchor.name=="SelfScale"
    for g in l.GAPS:
        loc=l.array(g)
        v=torch.randn(5,28,75,device="cuda")
        z=torch.randn(3,72,128,128,device="cuda")
        d=l.read(z,g)
        u,w=l.gather(d["history"],g)
        assert u.shape==(3,l.N,3,75)and w.shape==(3,l.N,16)
        print("price",g,len(l.past(g)[0]),flush=True)
        torch.testing.assert_close(e.akr(v,g,0),e.ex.krige(v,g,l.OLD).double(),rtol=2.e-5,atol=1.e-5)
        for a in range(3):
            y=e.h53(anchor,v,g,a)
            x=e.akr(v,g,a)
            assert y.isfinite().all()and x.isfinite().all()
            assert e.increments(v,g,a).shape[-1]==33
            torch.testing.assert_close(e.h53(anchor,-v,g,a),-y,atol=1.e-5,rtol=1.e-5)
            print(g,a,y.std().item(),x.std().item(),flush=True)
    print("pass",flush=True)


if __name__=="__main__":main(Path(sys.argv[1]))
