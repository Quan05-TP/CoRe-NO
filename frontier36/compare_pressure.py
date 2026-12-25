"""Equivalence checks for the portable simulator on complete trajectories."""
import torch
from . import pressure as P
from escape30 import curriculum


def check():
    from continuum25 import quartet as Q
    torch.set_num_threads(1)
    Q.wave.MAX_SPEED=1.85
    with curriculum.exact():
        for n in (80,100,128,140):
            torch.testing.assert_close(P.area(n,"cpu"),Q.area(n,"cpu"),atol=0.,rtol=0.)
            for layer in (True,False):
                seed=364681+int(layer)*200+n
                a=P.wave_quartet(layer,n,3,seed,"cpu")
                b=Q.wave_quartet(layer,n,3,seed,"cpu")
                assert a[2]==b[2]
                assert torch.equal(a[0],b[0])and torch.equal(a[1],b[1])
                r,s=P.solver(a[0],a[1],1.,True)
                assert s==Q.wave.substeps(n,1.)
                u=a[0]
                v=None
                for i in range(9):
                    z=Q.wave.reference(u,v,a[1]*(n/(20.*s)),i==0)
                    torch.testing.assert_close(r(),z,atol=0.,rtol=0.)
                    u,v=z,u
                if not torch.cuda.is_available():continue
                q=P.pressure(seed,layer,n,4,"cuda",True)
                a=Q.pressure(seed,layer,n,4,"cuda",True)
                err=(a-q).abs()
                print("mesh",n,layer,float(err.max()),float(err.square().mean().sqrt()),flush=True)
                assert err.max()<.00015 and err.square().mean().sqrt()<.000012


if __name__=="__main__":check()
