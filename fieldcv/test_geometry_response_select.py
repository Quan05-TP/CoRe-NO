"""Synthetic tests for the post hoc simplification, with no dataset access."""
import unittest
from .test_geometry_response import synthetic
from .geometry_response_select import np, dispatch, support_score, PRIMARY


class SelectorTest(unittest.TestCase):
    def test_reference_only(self):
        s,z = synthetic('smooth','complement')
        h = support_score(s,z)
        self.assertEqual(h,support_score(s,dict(z,x=z['x']*3.)))
        with self.assertRaises(ValueError):
            support_score(s,dict(z,y=None))
        self.assertEqual(dispatch(s,z,False)[1],PRIMARY)

    def test_linear_gate(self):
        s,z = synthetic('smooth')
        f = s['x'][:, -1, 3]
        Y = f[:,None,None]*np.ones_like(s['y'])
        s = dict(s,y=Y)
        self.assertEqual(dispatch(s,z)[1],'linear_same_prior')
        self.assertEqual(dispatch(s,z,False)[1],'ridge_same_prior')


if __name__ == '__main__':
    unittest.main()
