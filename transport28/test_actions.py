import unittest
import numpy as np
from . import plan as A


class Input(unittest.TestCase):
    def test_registry(self):
        A.check()
        entries=A.inventory()
        self.assertEqual(len(entries),A.SIZE)
        for j in range(8):
            fits=A.training(j)
            self.assertEqual({s for m,a,s in fits},{A.P.SEEDS[j]})
            self.assertEqual(len(fits),len(A.ADDED))
        g=np.random.RandomState(415).normal(size=(A.N,75)).astype("f4")
        tr=A.transform(g[A.ORDER])[A.RESTORE]
        for p,(a,b)in zip(np.split(tr,3),A.UNITS):
            np.testing.assert_array_equal(p,g*a+b)

    def test_layout(self):
        from . import families as B
        grid=B.geometry(A.MODE)
        self.assertEqual(len(set(map(tuple,grid[:75]))),75)
        self.assertFalse(np.all((grid[:75,:2]>=5)&(grid[:75,:2]<15),axis=1).any())
        self.assertTrue(np.all(grid[75:91,2]==2))
        np.testing.assert_array_equal(grid[75:91]-[0,0,1],grid[91:])
        self.assertTrue(np.all((grid[75:91,:2]>=8)&(grid[75:91,:2]<12)))

    def test_kernel(self):
        from . import families as K
        m=K.geometry(A.MODE)
        cols=np.arange(75)
        rng=np.random.RandomState(911)
        bank=list(K.dispersion(m))+list(K.local(m))
        for k in rng.choice(len(bank),27,replace=False):
            label,entry=bank[k]
            key,prec,vol,gain=K.law(label,entry,.0001)
            np.testing.assert_allclose(prec.sum(1),0.,atol=1.e-7)
            np.testing.assert_allclose(gain.sum(0),0.,atol=2.e-8)
            noise=np.eye(75)*.0001
            # Independent augmented-system solve for ordinary kriging.
            kkt=np.ones((76,76))
            kkt[:75,:75]=entry[:,:75]+noise
            kkt[-1,-1]=0.
            target=np.zeros((76,16))
            target[:75]=entry[:,75:91]-entry[:,91:]
            other=np.linalg.solve(kkt,target)[:75]
            np.testing.assert_allclose(other,gain,rtol=1.e-7,atol=1.e-8)

    def test_regret(self):
        import torch
        from . import ambiguity as D
        from . import audit
        u,M=D.represent()
        rng=np.random.RandomState(2512904)
        a,b=torch.as_tensor(rng.normal(size=(2,170,16)))
        y,t=D.action(a,b,u,M)
        parts=((y@u.T)**2)@M
        for endpoint in (a,b):
            cross=((endpoint@u.T)*(y@u.T))@M
            self.assertGreater(float((cross-parts).min()),-1.e-10)
        data=np.concatenate((np.zeros_like(a),a.numpy(),b.numpy()),1)
        self.assertLess(audit.check_projection({"detail":data,"deep":y.numpy()}),1.e-12)
        self.assertTrue((D.action(a,-a,u,M)[0].abs()<1.e-13).all())
        torch.testing.assert_close(D.action(a,a,u,M)[0],a)


if __name__=="__main__":
    unittest.main()
