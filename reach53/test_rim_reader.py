import unittest
import torch
import numpy as np
from .rim_reader import build,ARMS,matrices,objective
from .rim_source import numerical,analytic,Pad,views
from .rim_plan import axes,rings,GAPS,K
from .rim_invert import data


class TestRimReaders(unittest.TestCase):
    def test_source(self):
        # One step in the target even for step-two exterior histories.
        a=torch.arange(11,dtype=torch.float32)[None,:,None,None].expand(3,11,128,128)
        t=numerical(a,64,743)
        assert t.shape==(192,94)
        assert (t[:,78:]==1.).all()
        assert t[:,75].min()==0. and t[:,75].max()==23.
        assert set(t[:,76].tolist())=={1.,2.}
        aa=analytic(1,1,16,"cpu")
        bb=analytic(1,1,16,"cpu")
        cc=analytic(2,1,16,"cpu")
        assert torch.equal(aa,bb)and not torch.equal(aa,cc)
        for j in range(24):
            for s in (1,2):
                pad=Pad(j,s)
                assert pad.sites()[:25]==list(rings(GAPS[j//K])[j%K])
                assert pad.times()==(-2*s,-s,0)

    def test_purchases(self):
        x=np.random.default_rng(20).normal(size=(14,5,225)).astype('f')
        for g,j,s,b in views(dict(x=x,dt=np.arange(1.,15.,dtype='f'))):
            assert b.shape==(14,78)
            np.testing.assert_array_equal(b[:,:75].numpy(),data([(g,j,s)],x)[0])
            assert torch.all(b[:,75]==GAPS.index(g)*K+j)
            assert torch.all(b[:,76]==s)
            assert torch.all(b[:,77]==torch.arange(1,15))

    def test_exact_dipole(self):
        from .geometry import CORE
        m=matrices()
        xy=axes()["xy"]
        slope=np.array([.3,-2.1])
        changes=xy @ slope+4.
        diff=changes[:,:12]-changes[:,12:24]
        estimated=np.einsum("bi,bij->bj",diff,m["lift"])
        goal=((np.asarray(CORE)+.5)@slope)@m["proj"]
        np.testing.assert_allclose(estimated,np.tile(goal,(24,1)),atol=2e-7)
        np.testing.assert_allclose(estimated,-estimated[:,::-1],atol=2e-7)
        np.testing.assert_allclose(estimated@m["proj"],estimated,atol=2e-7)

    def test_model(self):
        torch.manual_seed(441)
        batch=torch.randn(24,94)
        batch[:,75]=torch.arange(24)
        batch[:,76]=1+torch.arange(24)%2
        batch[:,77]=.01
        a=batch[:,:78]
        b=a.clone()
        b[:,:75]=2.1-2.75*b[:,:75]
        constant=b.clone()
        constant[:,:75]=2.
        for method in ARMS:
            net=build(method)
            with torch.no_grad():
                torch.testing.assert_close(net(b),-2.75*net(a),atol=3.e-6,rtol=1.e-4)
                assert not net(constant).any()
            loss=objective(net,batch)
            loss.backward()
            assert torch.isfinite(loss)
            assert all(t.grad is not None and torch.isfinite(t.grad).all()for t in net.parameters())
