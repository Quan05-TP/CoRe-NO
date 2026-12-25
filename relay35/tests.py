"""Directional basis, finite information, sharp norm and unit tests."""
import torch
import numpy as np
from threadpoolctl import threadpool_limits
from . import guard,study as R,source as S,path as A,losses as M


def check():
    guard.test()
    R.chain.check()
    torch.set_num_threads(1)
    torch.manual_seed(5309)
    bank=S.make(None,None,None,None,device="cpu",tiny=True)
    z=torch.cat([v[:3].flatten(0,1)for v in bank])
    x,y=z[:,:75],40.*z[:,75:]
    a,b=A.basis()
    one=A.basis("OneFace")[0]
    assert one[:,512:].abs().max()<1.e-7 and a[:,512:].abs().max()>.001
    assert torch.equal(A.basis("NoTravel")[0],a)
    assert torch.equal(A.basis("NoTime")[0],a)
    assert torch.equal(A.basis("Swap")[0],a)
    assert (b.reshape(512,4,4,10).diff(dim=1).abs().max()>.0001)
    assert (A.basis("NoTime")[1].reshape(512,4,4,10).diff(dim=1).abs().max()<1.e-7)
    assert A.basis("NoTurn")[0][:,512:].abs().max()==0.
    for k in dict.fromkeys(A.TYPES+R.PILOT+R.chain.TYPES):
        net,fn=R.create(k,bank)
        p,q=net(x)
        loss=fn(p,y,q,net)
        assert torch.isfinite(loss)
        loss.backward()
        if k in A.TYPES+R.chain.TYPES:
            for name,t in net.named_parameters():
                assert t.grad is not None and torch.isfinite(t.grad).all(),(k,name)
            ladder=torch.tensor([[.1,.25,.5,.75,1.,1.25]])
            v=torch.randn_like(y)
            gain,truth=M.labels((y,v,None,ladder))
            assert (gain.abs()<=ladder+.00001).all()
            # Directional gain is concave including zero.
            h=torch.nn.functional.pad(gain,(1,0))
            r=torch.nn.functional.pad(ladder,(1,0))
            assert (torch.diff(torch.diff(h)/torch.diff(r))<=.00004).all()
        net.eval()
        saved=R.create(k,None)[0].eval()
        saved.load_state_dict(net.state_dict(),strict=True)
        with torch.no_grad():
            val=net(x)[0]
            torch.testing.assert_close(saved(x)[0],val,atol=.0001,rtol=.0002)
            torch.testing.assert_close(saved(x[3:4])[0],val[3:4],atol=.0001,rtol=.0002)
            assert val.shape==y.shape
            if k=="Motion":
                torch.testing.assert_close(net(.75*x+.3)[0],.75*val,atol=.0001,rtol=.001)
    print("tested",len(set(A.TYPES+R.PILOT+R.chain.TYPES)),"models")


if __name__=="__main__":
    with threadpool_limits(1):check()
