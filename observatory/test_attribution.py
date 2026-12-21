import unittest
from .attribution import upper


class TestOracle(unittest.TestCase):
    def test_upper(self):
        self.assertEqual(upper(0.,0.),(0.,0.))
        self.assertEqual(upper(-2.,1.),(0.,0.))
        self.assertEqual(upper(3.,1.),(1.,200.))
        self.assertEqual(upper(1.,1.),(.5,25.))
        for a in (-3.,0.,.25,.51,1.,1.7,4.):
            for c in (.001,.1,1.,5.):
                _,gain = upper(a,c)
                self.assertGreaterEqual(gain+1.e-10,max(100*(i/500*a-(i/500)**2*c)
                                                        for i in range(501)))
