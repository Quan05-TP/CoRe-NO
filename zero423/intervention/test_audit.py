import unittest
import numpy as np
import torch
from intervention import spectral, audit
from intervention.run import fresh


class AuditTests(unittest.TestCase):
    def test_pair_energy_decomposition(self):
        errors=np.array([[4.,2.],[-3.,1.],[0.,0.]])
        field=np.sqrt(np.mean(errors**2))
        change=np.sqrt(np.mean((errors[:,0]-errors[:,1])**2))
        parts=audit.partition_error(field,change)
        self.assertAlmostEqual(parts['pair_mean_rms']**2,np.mean(errors.mean(1)**2))
        self.assertAlmostEqual(parts['difference_share_pct'],100*(change/(2.*field))**2)
        with self.assertRaises(ValueError):
            audit.partition_error(1.,3.)

    def test_all_source_pixels_are_exterior(self):
        ids=spectral.indices()
        self.assertEqual(len(set(ids)),64)
        self.assertTrue((np.maximum(abs(ids//64-31.5),abs(ids%64-31.5))>=16).all())

    def test_identical_single_mode(self):
        b=spectral.basis('cpu').numpy()
        p=b[:,1,None]*b[None,:,2]
        x=np.zeros((8,4096,3))
        x[...,2]=np.arange(1.,9.)[:,None]*p.reshape(1,-1)
        y=.7*x[...,2,None]
        for paired in (True,False):
            z=spectral.fit(x,y[:,spectral.indices(),0],13,'cpu',paired)
            self.assertEqual(z['rank'],1)
            rows=spectral.evaluate(z,x,y,np.arange(len(y)),'cpu')
            self.assertLess(rows['test']['error'],1.e-9)
            self.assertLess(rows['difference']['error'],1.e-9)

    def test_joint_resampling(self):
        keys=[n for n,s in fresh()]
        x=np.arange(1.,33.)[None,:].repeat(3,0)
        result=audit.compare('CH','test',keys,'response',dict(Direct=x,Paired=x*.25))
        self.assertEqual([r['groups'] for r in result],[32,16,16])
        self.assertEqual(result[0]['family'],'primary')
        for r in result:
            self.assertAlmostEqual(r['gain_lo'],50.)
            self.assertAlmostEqual(r['gain_hi'],50.)

    def test_wrong_budget(self):
        with self.assertRaises(ValueError):
            audit.validate_fit(dict(models={}))

    def test_case_mismatch(self):
        row=dict(groups=256,mse_by_group={str(i):[1.] for i in range(256)},error=1.)
        broken=dict(row,mse_by_group={str(i+1):[1.] for i in range(256)})
        with self.assertRaises(ValueError):
            audit.arrays('RP','test',[dict(Direct=row,Paired=broken)]*3,[])


if __name__=='__main__':
    torch.set_num_threads(1)
    unittest.main()
