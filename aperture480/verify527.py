"""Check split-order invariance on fabricated tensors, without reading OADAT."""
import torch
from profiles512 import SALT,sample
from challenge527 import CONDITIONS,REGIMES,perturb

def check():
    torch.manual_seed(6671)
    torch.set_num_threads(1)
    src=torch.randn(40,32,320,dtype=torch.complex64)
    ids=torch.randperm(5000)[:40]
    for name in CONDITIONS:
        z=perturb(src,ids,name,SALT['test'])
        assert z.shape==src.shape and torch.isfinite(z).all()
        if name in REGIMES:assert torch.equal(z,sample(src,ids,name,SALT['test']))
        for j in range(4):
            b=perturb(src[j::4],ids[j::4],name,SALT['test'])
            assert torch.allclose(b,z[j::4],atol=2.e-6,rtol=.000001)
        if name=='dispersive':assert torch.allclose(z.abs(),src.abs(),atol=1.e-6)
        print('ok',name)
if __name__=='__main__':check()
