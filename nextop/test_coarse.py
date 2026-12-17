"""Coarse solver checks using only the synthetic training streams."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from . import coarse, synthetic


def panel(task,count=3):
    rows = list(synthetic.generate(task,'train',synthetic.SEED,count))
    return tuple(np.stack([r[k] for r in rows]) for k in ('x','q','y','w'))


class CoarseTest(TestCase):
    def test_input_only_no_fine_solve_and_exact_nodes(self):
        for task in synthetic.TASKS:
            x,q,_,_ = panel(task)
            for n in coarse.GRIDS:
                xy = (np.arange(n)+.5)/n
                nodes = np.stack(np.meshgrid(xy,xy),axis=-1).reshape(-1,2)
                steps = {16:43,24:64}[n]
                expected = synthetic.solve(task,x[0],n=n,steps=steps)[0]
                with patch.object(synthetic,'solve',side_effect=AssertionError), \
                        patch.object(synthetic,'generate',side_effect=AssertionError), \
                        patch.object(synthetic,'medium',wraps=synthetic.medium) as medium:
                    p,cost = coarse.predict(task,x,nodes,n=n)
                self.assertEqual(len(medium.call_args_list),len(x))
                for call in medium.call_args_list:
                    self.assertEqual(call.args[1],n)
                self.assertEqual(p.shape,(3,n*n,1))
                self.assertEqual(p.dtype,np.float64)
                np.testing.assert_allclose(p[0,:,0],expected.ravel(),atol=1.e-12)
                self.assertEqual(cost['steps'],steps if task=='Pulse' else 0)
                self.assertGreater(cost['wall_seconds'],0.)
                self.assertGreaterEqual(cost['cpu_seconds'],0.)
                self.assertEqual(cost['threads'],1)

    def test_physical_symmetry_and_batch_independence(self):
        for task in synthetic.TASKS:
            x,q,_,_ = panel(task)
            copy = x.copy()
            y,_ = coarse.predict(task,x,q,n=16)
            for i in range(len(x)):
                v,_ = coarse.predict(task,x[i:i+1],q[i],n=16)
                np.testing.assert_array_equal(v[0],y[i])
            np.testing.assert_array_equal(x,copy)
            x[:,:64,3] *= -1.
            neg,_ = coarse.predict(task,x,q,n=16)
            np.testing.assert_allclose(neg,-y,atol=1.e-12)
            x[:,:64,3] = 0.
            zero,_ = coarse.predict(task,x,q,n=16)
            self.assertFalse(zero.any())

    def test_dirichlet_faces_and_corner_order(self):
        x,_,_,_ = panel('Coated',1)
        n = 16
        h = (np.arange(n)+.5)/n
        q = np.array([(a,b) for a in (0.,1.) for b in h]+[(.23,0.),(.71,1.),(0.,0.),(1.,1.)])
        u,_ = coarse.predict('Coated',x,q,n=n)
        given = synthetic._boundary(x[0],n,0)[0]
        np.testing.assert_allclose(u[0,:2*n,0],given.ravel(),atol=1.e-12)
        np.testing.assert_array_equal(u[0,2*n:,0],0.)

    def test_metric_is_mean_object_rmse(self):
        y = np.array([[[3.],[12.]],[[4.],[4.]]])
        w = np.array([[5.,0.],[1.,1.]])
        summary = coarse.evaluate(np.zeros_like(y),y,w,train_sd=2.)
        self.assertEqual(summary['physical_errors'],[3.,4.])
        self.assertEqual(summary['physical_rmse'],3.5)
        self.assertEqual(summary['rmse'],1.75)
        with self.assertRaises(ValueError):
            coarse.evaluate(y,y,w,train_sd=-1.)
        with self.assertRaises(ValueError):
            coarse.evaluate(y,y,0.*w,train_sd=1.)

    def test_invalid_grids_and_inputs(self):
        x,q,_,_ = panel('Pulse',1)
        for n in (0,8,48,16.,-1):
            with self.assertRaises(ValueError):
                coarse.predict('Pulse',x,q,n=n)
        with self.assertRaises(ValueError):
            coarse.predict('Coated',x,q)
        with self.assertRaises(ValueError):
            coarse.predict('Pulse',x,q+1.)
        x[:,96:,5] = 0.
        with self.assertRaises(ValueError):
            coarse.predict('Pulse',x,q)

    def test_benchmark_is_training_only(self):
        with patch.object(synthetic,'generate',wraps=synthetic.generate) as source:
            record = coarse.benchmark(3,1)
        self.assertEqual([call.args[1] for call in source.call_args_list],['train','train'])
        self.assertEqual(len(record['results']),4)
        for r in record['results']:
            self.assertEqual(len(r['errors']),3)
            self.assertGreater(r['rmse'],0.)
