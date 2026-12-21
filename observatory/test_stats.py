"""Deterministic synthetic checks for the H10 statistical report."""
import json
import unittest

import numpy as np

from observatory import stats


def fixed(v):
    return np.tile(np.asarray(v,dtype="f8"),(8,1))


class Contrasts(unittest.TestCase):
    def test_known_ratio_and_seed_wins(self):
        z = np.arange(1.,41.).reshape(8,5)
        ids = ["a","a","a","b","c"]
        out = stats.contrast(.75*z,{"worse":2*z,"base":z},ids,draws=400)
        self.assertEqual(out["control"],"base")
        self.assertEqual(out["control_error"],20.5)
        self.assertAlmostEqual(out["gain_pct"],25.)
        self.assertEqual(out["seed_wins"],8)
        self.assertEqual(out["blocks"],3)
        self.assertEqual(out["n"],5)
        self.assertTrue(out["stable"])
        for p in stats.SCHEMES:
            for k in ("lo95","hi95","lower_one_sided95"):
                self.assertAlmostEqual(out[p+k],25.)
        self.assertEqual(json.loads(json.dumps(out,allow_nan=False)),out)
        worse = .2*z
        worse[-1] = z[-1]*1.0005
        r = stats.contrast(worse,{"base":z},ids,draws=400)
        self.assertEqual(r["seed_wins"],7)
        self.assertGreater(r["adjusted_lower"],0.)
        self.assertFalse(r["stable"])

    def test_reselection_changes_each_draw(self):
        a,b = fixed([1.,3.]),fixed([3.,1.])
        p = fixed([1.5,1.5])
        r = stats.contrast(p,{"B":b,"A":a},["x","y"],draws=512)
        self.assertEqual(r,stats.contrast(p,{"A":a,"B":b},["x","y"],draws=512))
        self.assertEqual(r["control"],"A")
        self.assertAlmostEqual(r["gain_pct"],25.)
        # In unbalanced bootstrap samples the better control always scores 1.
        self.assertAlmostEqual(r["lo95"],-50.)
        self.assertAlmostEqual(r["hi95"],25.)
        self.assertFalse(r["stable"])
        for p in ("block_","crossed_","crossed_track_"):
            self.assertEqual(r[p+"lo95"],r["lo95"])
            self.assertEqual(r[p+"hi95"],r["hi95"])

    def test_crossed_block_exact_against_integer_expansion(self):
        rng = np.random.default_rng(20)
        z = rng.uniform(.4,1.4,(4,8,6))
        ids = ("a","a","b","b","b","c")
        draws,seed = 1091,33
        out,samples = stats._panel(z[0],dict(zip("abc",z[1:])),ids,draws,seed)
        # Expand each multiset of unequal blocks back to raw observations.
        bw = np.random.default_rng([seed,1,0]).multinomial(3,[1/3]*3,size=draws)
        sw = np.random.default_rng([seed,2,0]).multinomial(8,[.125]*8,size=draws)
        obs = np.random.default_rng([seed,0,0]).multinomial(6,[1/6]*6,size=draws)
        expected = []
        for b,s,u in zip(bw,sw,obs):
            idx = np.repeat(np.arange(6),b[[0,0,1,1,1,2]])
            tr = np.repeat(np.arange(6),u)
            seed_idx = np.repeat(np.arange(8),s)
            def gain(x):
                scores = x.mean(axis=(1,2))
                return 100.*(1.-scores[0]/min(scores[1:]))
            expected.append([gain(z[:,:,tr]),gain(z[:,:,idx]),
                             gain(z[:,seed_idx,:][:,:,idx]),gain(z[:,seed_idx,:][:,:,tr])])
        np.testing.assert_allclose(samples,np.asarray(expected).T,atol=1e-11,rtol=1e-10)
        self.assertEqual(out["blocks"],3)
        result = stats.contrast(z[0],dict(zip("abc",z[1:])),ids,draws,seed)
        limits = np.quantile(np.asarray(expected)[:,:3],[.025,.05],axis=0)
        self.assertAlmostEqual(result["adjusted_lower"],min(limits[0]))
        self.assertAlmostEqual(result["one_sided_lower"],min(limits[1]))

    def test_tied_and_invalid(self):
        a = fixed([1.,1.])
        r = stats.contrast(a,{"same":a},["a","b"],100)
        self.assertEqual(r["seed_wins"],0)
        self.assertFalse(r["stable"])
        p = stats.contrast(a*(1.-1.e-10),{"b":a},["a","b"],100)
        self.assertFalse(p["stable"])
        for controls,ids in (({},["a","b"]),({"x":a},["a","a"]),({"x":a},["a",""]),
                             ({"x":a},["a","b","c"]),({"x":a[:-1]},["a","b"]),
                             ({"x":a*0},["a","b"]),({"x":a*np.nan},["a","b"]),
                             ({"x":-a},["a","b"])):
            with self.assertRaises(ValueError):
                stats.contrast(a,controls,ids,draws=100)

    def test_family_weighting_and_shared_acoustic_seed(self):
        z = np.ones((8,4))
        inputs = {t:((1-g/100.)*z,{"c":z},list("abcd"))
                  for t,g in zip(stats.PANELS,(10,20,-30,90))}
        out = stats.macro(inputs,draws=200)
        self.assertAlmostEqual(out["panel"]["gain_pct"],22.5)
        self.assertAlmostEqual(out["family"]["gain_pct"],25.)
        self.assertAlmostEqual(out["family"]["crossed_lo95"],25.)
        self.assertEqual(out["family"]["n"],16)
        self.assertEqual(json.loads(json.dumps(out,allow_nan=False)),out)
        shift = np.linspace(-.5,.5,8)[:,None]
        for i,t in enumerate(("Acoustic","Maze")):
            inputs[t] = (z+(-1)**i*shift,{"base":z},list("abcd"))
        out = stats.macro(inputs,draws=200)
        for row in out.values():
            self.assertAlmostEqual(row["crossed_lo95"],row["gain_pct"])
            self.assertAlmostEqual(row["crossed_hi95"],row["gain_pct"])
        del inputs["RB"]
        with self.assertRaises(ValueError):
            stats.macro(inputs,draws=200)


if __name__=="__main__":
    unittest.main()
