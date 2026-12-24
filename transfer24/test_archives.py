"""Curator isolation and numerical extraction checks on synthetic inputs only."""
import unittest
import numpy as np

from . import archive as A
from . import kon as K


class Aperture(unittest.TestCase):
    def test_no_access(self):
        r = np.random.default_rng(366)
        x = r.normal(size=(2,15,20,20))
        first, delta = A.masked(x)
        altered = x.copy()
        altered[:, :, 5:15, 5:15] += r.normal(size=(2,15,10,10))
        altered[:, -2:] += 1.e3
        z, other = A.masked(altered)
        np.testing.assert_array_equal(z, first)
        self.assertEqual(first.shape, (2,124))
        self.assertFalse(np.array_equal(delta, other))
        f = x.astype("<f4")
        np.testing.assert_array_equal(delta[:, -1], f[:, -1, 5:15, 5:15]-f[:, -2, 5:15, 5:15])
        from observatory.h22.bank import geometry, MODES
        for layout in MODES:
            plan, col = geometry(layout)
            self.assertEqual(len(set(col)),75)
            i,j,t = plan.T
            np.testing.assert_array_equal(first[:,col], f[:, t+12, i,j])
            self.assertTrue((t <= 0).all())
            np.testing.assert_array_equal(col[:16], np.arange(16))

    def test_native_leakage(self):
        z = .5-.5*np.cos(np.pi*(np.arange(128)+.5)/128)
        x = np.arange(128)/128.
        a,b = K.quadrature()
        for m, p in ((a,x),(b,z)):
            np.testing.assert_allclose(m.sum(1), 1.)
            inside = (p>=.25)&(p<.75)
            self.assertEqual(m[np.r_[0:5,15:20]][:,inside].max(), 0.)
            self.assertEqual(m[5:15][:,~inside].max(), 0.)
        mask = ((x>=.25)&(x<.75))[:,None]&((z>=.25)&(z<.75))[None,:]
        v = np.broadcast_to(1.-z, (100,128,128)).copy()
        before = K.project(v)
        v[:,mask] += np.arange(100)[:,None]
        after = K.project(v)
        np.testing.assert_array_equal(before[0], after[0])
        self.assertLess(np.max(np.abs(after[1]-1.)),1.e-5)
        self.assertEqual(after[0].shape,(4,124))

    def test_file_reader(self):
        x = K.Stream([b"abcd", b"efgh", b"ij"])
        self.assertEqual(x.take(2), b"ab")
        self.assertEqual(x.take(6), b"cdefgh")
        self.assertEqual(x.take(1), b"i")
        with self.assertRaises(ValueError):
            x.take(2)
        with self.assertRaises(ValueError):
            K.check_header(b"0"*50)
        self.assertEqual(K.basename(3), "Benard_data_nx_128_nz_128_nt_100_600-800.npz")
        self.assertEqual(A.OFFSETS[0]+7008,9492)
        self.assertEqual(A.OFFSETS[-1]+7008,9731)


if __name__ == "__main__":
    unittest.main()
