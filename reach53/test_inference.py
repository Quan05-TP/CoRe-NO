import unittest
import numpy as np
from . import protocol as p
from .inference import design,panel_risks,comparison,criterion,benefit,aggregate


class Inference(unittest.TestCase):
    def test_resampling(self):
        n="Layer"
        plan=design(reps=81,count=3,sizes={n:5})
        rng=np.random.default_rng(253)
        data=rng.uniform(size=(3,4,5,2))
        ref=rng.uniform(size=(5,2))
        est=panel_risks(plan,n,data,ref,block=11)
        self.assertEqual(est.shape,(85,4,2))
        for i in range(len(est)):
            s=np.repeat(np.arange(3),plan.seeds[i].astype(int))
            u=np.repeat(np.arange(5),plan.panels[n][i].astype(int))
            direct=data[s][:,:,u].sum(2).mean(0)/ref[u].sum(0)
            np.testing.assert_allclose(direct,est[i],rtol=1.e-13)
        ref[:,0]=0.
        self.assertTrue(np.isnan(panel_risks(plan,n,data,ref)[:,:,0]).all())

    def test_joint(self):
        # B wins some panels and C wins the rest. Global and panel
        # minima must differ. Flip their identities in bootstrap rows.
        models=("A","B","C")
        x=np.ones((6,109,3,3))
        x[:2,:,1]=.8
        x[2:,:,2]=.8
        x[:,:,0]=.7
        x[:,9::2,1:]=x[:,9::2,1:][:,:,::-1]
        def run(metric,how="envelope"):
            return comparison(x,models,"A",("B","C"),metric,how)
        z=run("spatial")
        self.assertAlmostEqual(z["point"],12.5)
        self.assertAlmostEqual(z["lo"],12.5)
        self.assertAlmostEqual(z["hi"],12.5)
        self.assertEqual(z["positive"],8)
        self.assertEqual(z["selections"][1],{"B":50,"C":50})
        g=run("spatial","global")
        self.assertAlmostEqual(g["right"],.84)
        self.assertAlmostEqual(g["left"],.7)
        b={"spatial":z,"full":run("full")}
        self.assertTrue(criterion(b,b)["strict"])
        x[:,:,0,1]=.81
        c={"spatial":z,"full":run("full")}
        self.assertFalse(criterion(b,c)["passed"])
        x[:,:,0,1]=.805
        d={"spatial":z,"full":run("full")}
        self.assertTrue(criterion(b,d)["passed"])
        self.assertFalse(criterion(b,d)["strict"])

    def test_seed_signs(self):
        x=np.ones((6,21,2,3))
        x[:,1:4,0]=1.2
        x[:,4:9,0]=.6
        v=comparison(x,("A","B"),"A",("B",),"spatial")
        self.assertEqual(v["positive"],5)
        self.assertAlmostEqual(v["point"],0.)
        self.assertEqual(v["undefined"],0)
        self.assertTrue(np.isnan(benefit(1.,0.)))


if __name__=="__main__":unittest.main()
