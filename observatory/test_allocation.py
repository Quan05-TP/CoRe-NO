"""Synthetic checks only, including the two scoring gates."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from . import allocation as a, allocation_score as sc


class Tests(unittest.TestCase):
    def test_nested_rank_and_move(self):
        sets = a.sites()
        expanded = []
        for layout,loci in sets.items():
            small = set(map(tuple,loci["15x5"]))
            big = set(map(tuple,loci["25x3"]))
            self.assertTrue(small<big)
            self.assertEqual(small,set(map(tuple,loci["15x3"])))
            self.assertEqual(len(big),25)
            expanded.append(big-small)
            for design,xy in loci.items():
                phase = np.pi/3*(xy.sum(1)-8)
                rank = np.linalg.matrix_rank(np.stack((np.cos(phase),np.sin(phase)),1),tol=1e-10)
                expected = 1 if layout=="H9" and len(xy)==15 else 2
                self.assertEqual(rank,expected)
                n,f = a.DESIGNS[design]
                self.assertEqual(n*f,45 if design=="15x3" else 75)
        self.assertEqual(*expanded)
        for design in a.DESIGNS:
            one = set(map(tuple,sets["H9"][design]))
            two = set(map(tuple,sets["Shift"][design]))
            self.assertEqual(one-two,{(4,4)})
            self.assertEqual(two-one,{(4,5)})

    def test_measured_values_only(self):
        rng = np.random.default_rng(14)
        x = rng.normal(size=(3,5,20,20))
        for geo in a.sites().values():
            for d,xy in geo.items():
                n,frames = a.DESIGNS[d]
                available = np.full_like(x,np.nan)
                available[:,-frames:,xy[:,0],xy[:,1]] = x[:,-frames:,xy[:,0],xy[:,1]]
                z,mu,sd = a.observe(available,xy,frames)
                self.assertEqual(z.shape,(3,n*frames))
                np.testing.assert_array_equal(z,a.observe(x,xy,frames)[0])
                np.testing.assert_allclose(z.reshape(3,frames,n)*sd+mu,
                                           x[:,-frames:,xy[:,0],xy[:,1]])
                bad = xy.copy()
                bad[0] = [5,5]
                with self.assertRaises(ValueError):
                    a.observe(x,bad,frames)
                duplicate = xy.copy()
                duplicate[0] = duplicate[1]
                with self.assertRaises(ValueError):
                    a.observe(x,duplicate,frames)

    def test_kernel_selection_independence(self):
        r = np.random.default_rng(8731)
        shapes = [(18,45),(18,2,100),(8,45),(8,2,100),(4,45)]
        x,y,v,w,q = (r.normal(size=s) for s in shapes)
        for arm,n in (("Ridge",4),("KRR",12)):
            predictor,record = a.fit(x,y,v,w,arm)
            losses = [row["loss"] for row in record["candidates"]]
            self.assertEqual(len(losses),n)
            self.assertEqual(record["selected"],int(np.argmin(losses)))
            self.assertAlmostEqual(min(losses),a.loss(predictor(v),w))
            np.testing.assert_allclose(predictor(q)[:1],predictor(q[:1]),atol=1.e-12)
            self.assertEqual(predictor(q).shape,(4,2,100))

    def test_spectral_identical_on_original_grid(self):
        xy = a.sites()["H9"]["15x5"]
        r = np.random.default_rng(865)
        x = r.standard_normal((4,5,20,20))
        z,_,_ = a.observe(x,xy,5)
        q = np.zeros_like(x)
        q[:,:,a.panel.MASK] = z.reshape(4,5,15)
        expected = a.physics.predict(q)["Physics"]
        model = a.spectral(xy,5)
        got = model(z)
        np.testing.assert_allclose(got,expected,rtol=1.e-10,atol=1.e-10)
        np.testing.assert_allclose(model(z[:1]),got[:1],atol=1.e-10)

    def test_seals_and_missing_main(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            allocation = root/"allocation"
            allocation.mkdir()
            with self.assertRaises(FileNotFoundError) as fail:
                sc.check(root,root/"absent","0"*64)
            self.assertEqual(Path(fail.exception.filename).name,"audit.json")
            (allocation/"seal.json").write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError,"allocation seal"):
                sc.allocation_check(root,"0"*64)
            with self.assertRaisesRegex(ValueError,"inventory"):
                sc.allocation_check(root,a.sha(allocation/"seal.json"))
            main = root/"report"
            main.mkdir()
            (main/"audit.json").write_bytes(b'{"pin":"invalid"}')
            with self.assertRaisesRegex(ValueError,"pin"):
                sc.check(root,main,"0"*64)
            with self.assertRaises(ValueError):
                a.arrays(root,"labels","Acoustic","test")
            with self.assertRaises(ValueError):
                a.arrays(root,"queries","CFD","val")
            with self.assertRaises(ValueError):
                a.put(allocation/"seal.json",b"another")

    def test_metrics_and_counts(self):
        self.assertEqual(len(a.names()),26)
        self.assertEqual(len(set(sc.comparisons())),27)
        rng = np.random.default_rng(233)
        y = rng.normal(size=(64,2,100))
        hold = np.repeat(y.mean(1,keepdims=True),2,axis=1)
        err,skill = sc.metrics(hold,y)
        self.assertAlmostEqual(skill,0.)
        np.testing.assert_allclose(err["change_center"],sc.rms(sc.signed(y)[:,a.CENTER]))
        e,s = sc.metrics(y,y)
        self.assertEqual(s,100.)
        self.assertFalse(any(v.any() for v in e.values()))

    def test_contrast_sign_and_macros(self):
        mock = {}
        groups = {}
        for task in a.TASKS:
            groups[task] = [str(k) for k in range(64)]
            for layout in a.LAYOUTS:
                for design in a.DESIGNS:
                    for arm in a.ARMS:
                        val = .5 if design=="25x3" else 1.
                        mock[task,layout+"."+design,arm] = {
                            metric:np.full(64,val) for metric in sc.METRICS}
        paired,means = sc.intervals(mock,groups,draws=100)
        self.assertEqual(len(paired),432)
        self.assertEqual(len(means),216)
        for r in paired+means:
            self.assertAlmostEqual(r["gain_pct"],50. if r["design"].endswith("25x3")
                                   and not r["control"].endswith("25x3") else 0.)
            self.assertNotIn("seed_wins",r)
            self.assertNotIn("stable",r)


if __name__=="__main__":
    unittest.main()
