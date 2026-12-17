"""Synthetic query-set checks, no external data."""
import unittest
from .test_geometry_response import synthetic
from .geometry_response_sparse import np, op, face_pair, fallback, predict, thin


class SparseCloudTest(unittest.TestCase):
    def test_no_gap_and_unchanged_output(self):
        s,z = synthetic('smooth')
        self.assertIsNone(face_pair(z['q'][0]))
        np.testing.assert_allclose(op.predict(s,z),predict(s,z),atol=1.e-8)
        sub, idx = thin(z,.5,734)
        np.testing.assert_array_equal(sub['q'],z['q'][:,idx])
        np.testing.assert_allclose(sub['w'].sum(1),1.)

    def test_dense_gap_precedence_and_thin_candidate(self):
        s,z = synthetic('gap')
        self.assertIsNotNone(op.gap_evidence(z['q'][0]))
        np.testing.assert_allclose(predict(s,z),op.predict(s,z),atol=1.e-8)
        sub, idx = thin(z,.125,705)
        geometry = face_pair(sub['q'][0])
        self.assertIsNotNone(geometry)
        self.assertEqual(geometry['axis'],0)
        self.assertTrue(np.isfinite(fallback(s,sub,geometry)).all())
        perm = idx.argsort()
        self.assertEqual(geometry,face_pair(sub['q'][0][perm]))
        with self.assertRaises(ValueError):
            fallback(s,dict(sub,y=None),geometry)


if __name__=='__main__':
    unittest.main()
