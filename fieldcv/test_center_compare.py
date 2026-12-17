import unittest
from . import center_compare as c
import numpy as np


class Compare(unittest.TestCase):
    def test_paired(self):
        names=['no_mode','shared','head','QPE.clock','QPE.updates']
        rng=np.random.default_rng(8)
        v=1+rng.random((1,5,30,3))
        values=v*np.array([1.2,1.,.5,1.4,2.])[:,None,None,None]
        rows=list(c.contrast('HX',names,values,501))
        r=next(d for d in rows if d['model']=='head' and d['control']=='shared')
        self.assertEqual(r['seed_wins'],5)
        self.assertEqual(r['target_wins'],30)
        self.assertTrue(r['stable'])
        for k in ('gain','lo','hi'):
            self.assertAlmostEqual(r[k],.5)

    def test_timing(self):
        a={'HX':(['shared'],np.ones((1,5,23,5)))}
        t={('HX','shared',s):dict(fit_predict_cpu_s=2.) for s in c.SEEDS}
        r=c.panels(a,t)[0]
        self.assertEqual(r['channel3'],1.)
        self.assertEqual(r['worst_decile'],1.)
        self.assertEqual(r['fit_predict_cpu_s'],2.)
        self.assertNotIn('gpu_train_s',r)

    def test_query_guard(self):
        with self.assertRaises(ValueError):
            c.ex.predict('LDC','shared',{},dict(y=True))

    def test_plan(self):
        cfg=c.ex.policy()
        self.assertEqual(c.ex.sha(c.ex.encode(cfg)),c.EXT)
        self.assertEqual(len(cfg['nets']),16)
