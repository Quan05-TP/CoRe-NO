"""Small fabricated-data regression checks. No archived response is read."""
import numpy as np
from . import plan as A


def check():
    A.check()
    raw = np.zeros((A.N,75), np.float32)
    raw[:,0] = np.arange(A.N)
    assert np.array_equal(raw[A.ORDER][A.RESTORE],raw)
    assert {i for sl in A.CUT.values() for i in range(sl.start,sl.stop)} == set(range(A.N))
    assert len(set(A.ARMS)) == 126
    assert A.SIZE == 960


def masking():
    from .sampling import history, SITES, uniform
    rng = np.random.default_rng(1337)
    a = rng.standard_normal((3,7,20,20)).astype("f4")
    x = history(a)
    b = a.copy()
    b[:,5:] *= 72
    b[:,:,5:15,5:15] += 400
    assert np.array_equal(x, history(b))
    c = np.zeros_like(b)
    for i,(u,v,t) in enumerate(SITES):
        c[:,4+t,u,v] = i+1.
    assert np.array_equal(history(c)[2],np.arange(1,76))
    for n in (64,100,128,256):
        z = uniform(n)
        assert np.all((z>0).sum(0)==1)
        np.testing.assert_allclose(z.sum(1),1.)


def compare(device="cpu"):
    import torch
    from . import deploy as D
    from response26 import forecast as F, audit as E
    torch.set_num_threads(1)
    torch.manual_seed(271239)
    mode = A.MODE
    def data(n):
        x = torch.randn(n,75,device=device)*.014
        x[n//2:] += .5
        return x,F.C.diagnose(x,mode)
    x,c = data(384)
    y = torch.randn(len(x),16,device=device)*.01
    z,b = data(A.N)
    cal = (x,c,y,None)
    test = (z,b,None)
    with torch.no_grad():
        for name in (A.P.NOMINEE,A.P.ADDED[1],A.R.NAMES[0],A.R.NAMES[-1]):
            net = F.U.create(mode,name,None)[0].to(device).eval()
            base,_ = F.inference(net,name,test,cal,device)
            entire,_ = D.predict(net,name,test,cal,device)
            assert set(base)==set(entire)
            for k,r in base.items():
                assert np.array_equal(entire[k][:len(r)],r), k
            if name == A.P.NOMINEE:
                print("quadrature",E.check_law(entire))
            print("identical",name,len(z),flush=True)


if __name__ == "__main__":
    check()
    masking()
    compare()
