"""Guard masking and disjoint wave and mixing coordinates."""
import unittest
import numpy as np
from . import collect as C, mixing as M


class DataChecks(unittest.TestCase):
    def test_offset(self):
        self.assertEqual(len(M.TIMES),91)
        positions={M.offset(i,j) for i in range(3) for j in M.TIMES}
        self.assertEqual(len(positions),3*91)
        self.assertEqual(M.offset(0,0),M.OFFSET+64*128*128*4)
        self.assertEqual(M.offset(1,0)-M.offset(0,0),101*128**3*4)
        self.assertEqual(M.offset(2,100)+64*M.B,M.OFFSET+3*101*128**3*4)

    def test_times(self):
        v=np.broadcast_to(np.arange(11,101,dtype="f4")[:,None,None],(90,128,128))
        a=M.project(v)
        np.testing.assert_array_equal(a[:,12,9,9],M.CUTS)
        np.testing.assert_array_equal(a[:,14,0,0],np.array(M.CUTS)+2)
        expected=np.arange(11,101,dtype="f4")
        np.testing.assert_array_equal(a.reshape(90,20,20)[:,12,5],expected)

    def test_exterior(self):
        v=np.zeros((90,128,128),"f4")
        v[:,32:96,32:96]=1.
        x=M.project(v)
        z=np.zeros_like(x)
        z[:,:,5:15,5:15]=1.
        np.testing.assert_array_equal(x,z)
        i,j,t=np.transpose(C.R.S.GRID)
        self.assertFalse(x[:,t+12,i,j].any())
        self.assertLessEqual(t.max(),0)

    def test_groups(self):
        r=list(C.roster())
        self.assertEqual(len(r),240+240+40+5)
        self.assertEqual(len(set(r)),len(r))
        self.assertEqual(sum(n for k,i,n in r),710)
        self.assertEqual(set(C.HEAT),set(range(200))-set(range(8))-set(range(44,116))-set(range(120,200)))
        self.assertEqual(set(i+7008 for i in C.WAVES),set(range(9732,9972)))
        self.assertFalse(set(C.WAVES)&set(C.R.WAVES))
        np.testing.assert_array_equal(np.sort(C.perm()),np.arange(C.N))


if __name__=="__main__":unittest.main()
