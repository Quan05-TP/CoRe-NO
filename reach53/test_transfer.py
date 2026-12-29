"""Contract checks with synthetic packets only."""
import unittest
import numpy as np
from . import transfer_data as d
from . import horizon_split as split


class TestArchive(unittest.TestCase):
    def test_labels(self):
        self.assertEqual(len({d.identity(t,534) for t in d.TASKS}),4)
        self.assertEqual([d.fixed_at(0,t) for t in d.TASKS],[3654,1571,534,534])
        for t in d.TASKS:
            self.assertEqual(d.fixed_at(95,t),t.rows-1)
            self.assertEqual(len(set(t.times)),8)
            self.assertLess(max(t.times),t.steps)

    def test_layout(self):
        y=np.arange(7*128*128,dtype="f").reshape(7,128,128)
        out=d.windows(y)
        self.assertTrue(np.all(out["y"]==128*128))
        self.assertTrue((out["scale"]==3).sum()==3)
        a,b=split.separate(out["pool"],out["dt"])
        self.assertEqual(a.shape,(3,15,29))
        self.assertEqual(b.shape,(3,15,6,48))
        y[0,0,0]=np.nan
        with self.assertRaises(AssertionError):d.windows(y)

    def test_ranges(self):
        for t in d.TASKS:
            n=65536*t.channels
            addresses=[12000+i*(n+4096) for i in t.times]
            runs=list(d.regions(addresses,n))
            self.assertTrue(all(0<size<=2097152 for pos,size in runs))
            for addr in addresses:
                self.assertEqual(sum(pos<=addr and pos+size>=addr+n for pos,size in runs),1)

    def test_range_reader(self):
        f=d.Bytes(85,{10:b"abcdef"})
        f.seek(12)
        b=bytearray(3)
        f.readinto(b)
        self.assertEqual(b,b"cde")
        self.assertEqual(f.tell(),15)
        with self.assertRaises(ValueError):f.readinto(b)
        self.assertEqual(f.seek(-3,2),82)
        with self.assertRaises(ValueError):f.readinto(b)

    def test_hdf5_driver(self):
        import h5py
        import io
        buffer=io.BytesIO()
        with h5py.File(buffer,"w")as archive:
            archive["solution"]=np.arange(12)
        raw=buffer.getvalue()
        wrapper=d.Bytes(len(raw),{0:raw})
        with h5py.File(wrapper,"r")as archive:
            np.testing.assert_array_equal(archive["solution"][:],np.arange(12))
