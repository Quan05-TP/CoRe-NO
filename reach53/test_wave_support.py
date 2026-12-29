"""Regression tests for controlled identifiability under the final layout."""
import unittest
import numpy as np
from .wave_support import (build, examples, GAPS, CORE, design, COMMON, PER,
                           NAMES, ELIGIBLE, SCALE)
from .wave_decode import decode, measure


class WaveTests(unittest.TestCase):
    def test_space_time_signatures(self):
        for g in GAPS:
            plan = design(g)
            marker,pulse,y,idx,code = build(g)
            self.assertEqual(len(code),6*PER)
            # Evaluate the analytic pulse directly, independently of the
            # integer support test used to select the templates.
            for j,r in enumerate(code):
                a,b,c,d = (r[k] for k in ("a","b","c","d"))
                def field(x):
                    u = x @ np.array([a,b,-c]) - d
                    return np.where(np.abs(u)<.5,np.cos(np.pi*u)**4,0.)
                v = field(plan)
                np.testing.assert_array_equal(v,pulse[j])
                self.assertFalse(v[:,:COMMON].any())
                self.assertEqual([NAMES[t] for t in np.flatnonzero(v.any(1))],
                                 [] if idx[j]<0 else [r["option"]])
                def interior(t):
                    return field(np.array([(x,z,t) for x,z in CORE]))
                inc = interior(0)-interior(-1)
                self.assertGreater(np.ptp(inc),0)
                np.testing.assert_array_equal(inc-inc.mean(),y[j])
                np.testing.assert_array_equal(marker[j],SCALE*(plan @ np.array([a,b,-c])))

    def test_positive_and_negative_controls(self):
        for g in GAPS:
            packet,y = decode(g)
            n = PER*len(ELIGIBLE)
            self.assertEqual(packet.shape,(2*n,77))
            np.testing.assert_array_equal(packet[:n,:COMMON],packet[n:,:COMMON])
            np.testing.assert_array_equal(packet[:n,75:],packet[n:,75:])
            self.assertTrue((packet[:n,:75]!=packet[n:,:75]).any(1).all())
            p = np.vstack((y,-y))
            exact = measure(p,y)
            self.assertEqual(exact["amplitude"],1.)
            self.assertEqual(exact["error"],0.)
            self.assertEqual(exact["odd_error"],0.)
            self.assertEqual(measure(0*p,y)["error"],1.)
            _,s,_,i,bg,_ = examples(g,"shuffled")
            self.assertEqual(len(s),n*n)
            for h in ELIGIBLE:
                self.assertEqual(int(np.sum(i==h)),PER*n)
            np.testing.assert_array_equal(bg.reshape(n,n,-1),
                                          np.broadcast_to(bg[:n],(n,n,COMMON)))
            _,hidden,_,_,_,_ = examples(g,"hidden")
            self.assertFalse(hidden.any())


if __name__ == "__main__":
    unittest.main()
