import unittest
import numpy as np
import torch
from .aperture import GAPS,N,contract,design,finish,make_packet
from .horizon_split import separate
from .horizon_forecast import packet,packets,references,LINEAR
from .horizon_readers import ALL,build


class Information(unittest.TestCase):
    def test_purchase(self):
        idx=contract()["index"]
        rng=np.random.default_rng(272411)
        n=5
        pool=rng.normal(size=(n,len(contract()["union"]))).astype("f")
        dt=rng.uniform(.05,2.,n).astype("f")
        a,b=separate(pool,dt)
        matrix=packets(a,b).reshape(3,n,N,77)
        for j,g in enumerate(GAPS):
            for k in range(N):
                other=pool.copy()
                mask=np.ones(pool.shape[1],bool)
                mask[idx[j,k]]=False
                other[:,mask]+=3.
                c,d=separate(other,dt)
                np.testing.assert_array_equal(a[j],c[j])
                obs=finish(pool,g,np.full(n,k),a[j,:,:27])
                expected=make_packet(obs,k,g,dt)
                np.testing.assert_array_equal(expected,packet(c[j],d[j,:,k],j,k))
                np.testing.assert_array_equal(expected,matrix[j,:,k])
        with self.assertRaises(AssertionError):packet(a[0],b[0],0,0)
        with torch.no_grad():
            for name in ALL:
                x=torch.from_numpy(matrix.reshape(-1,77).copy())
                net=build(name).eval()
                out=net(x)
                x[1:]=0.
                x[1:,76]=1.
                torch.testing.assert_close(net(x)[0],out[0],atol=2.e-5,rtol=1.e-4)

    def test_reference(self):
        rng=np.random.default_rng(7831)
        for j,g in enumerate(GAPS):
            for k,plan in enumerate(design(g)):
                z=rng.normal(size=(7,75))
                z[0]=0.
                q=references(z,plan)
                assert tuple(q)==LINEAR
                for r in q.values():
                    np.testing.assert_allclose(r[0],0.,atol=1.e-9)
