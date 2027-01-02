"""Synthetic parity checks on the compute host, without test data."""
from widefit531 import Inputs,ARMS,Extended
from bandwidth530 import expand,LIMITS,NF
import torch
from ledger529 import pieces
from blind529 import digest

def check():
    torch.set_num_threads(1)
    torch.manual_seed(53183)
    src=torch.randn(201,32,LIMITS[-1],dtype=torch.complex64)
    y=expand(src)
    obs=expand(src[:,:,:NF].contiguous())
    torch.testing.assert_close(y[:,:,:NF],obs)
    h=torch.randn(2,20,256,256)*.02
    z=torch.randn(2,13)
    side=torch.randn(2,3,256,256)
    v=Inputs(h,z,side)
    xf=v.float()
    vf=Inputs(h,z,-side).float()
    ref=torch.rand(2,256,256)
    for mode in ARMS:
        m=Extended(mode,8,1)
        a=m(xf)[0]
        b=m(vf)[0]
        assert torch.equal(a,b)==mode.startswith('narrow')
        loss=m.loss(xf,ref)[0]
        loss.backward()
        assert torch.isfinite(loss)and all(torch.isfinite(p.grad).all()for p in m.parameters())
        print('check',mode,float(loss),flush=True)
    print('bandwidth OK',flush=True)

if __name__=='__main__':check()
