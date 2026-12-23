"""Control the preselection timing repair and the raw channel check."""
import unittest
from pathlib import Path
import tempfile
import numpy as np
from . import initial,resolvable as V,blocks

class Resolution(unittest.TestCase):
    def test_conductive(self):
        a=np.zeros(initial.SHAPE)
        a[0]=(1.-(np.arange(32)+.5)/32.)[:,None,None]
        self.assertEqual(initial.audit(a)["maximum_error"][0],0.)
        with self.assertRaises(ValueError):initial.audit(a[[3,1,2,0,4,5]])
        b=a.copy()
        b[3]=a[0]
        with self.assertRaises(ValueError):initial.audit(b)
        with self.assertRaises(ValueError):initial.audit(a[:,::-1])

    def test_all_incident_files_marked_once(self):
        bad,keys=V.conflicts([["a","b"],["a","a"],["c"],["d","b"],["e","e"]])
        self.assertEqual(bad,(0,1,3,4))
        self.assertEqual(keys,set("abcde"))

    def test_pilot_exclusive(self):
        rng=np.random.default_rng(47024)
        v=rng.normal(size=(32,140))
        q=v.copy()
        q[:,16:]=rng.normal(size=(32,124))
        self.assertEqual(V.pilots(v),V.pilots(q))
        q[0,15]+=1.
        self.assertNotEqual(V.pilots(v),V.pilots(q))
        q[1,8]=np.nan
        with self.assertRaises(ValueError):V.pilots(q)

    def test_replay_times(self):
        from . import crossslab
        orders=[]
        for i in V.CENSUS:
            n,dt,burn,gap=crossslab.config(i)
            stride=round(gap/dt)
            count=round(burn/dt)
            values=list(V.candidates(count,stride))
            self.assertEqual(values[0],count-stride)
            self.assertEqual(values[-1],count%stride)
            self.assertTrue(all(k>=0 and (count-k)%stride==0 for k in values))
            orders.append(blocks.fold(i,"slab"))
        self.assertEqual(len(orders),34)
        self.assertEqual(orders.count("confirm"),1)
        self.assertEqual(orders.count("fit"),30)

    def test_untouched(self):
        with tempfile.TemporaryDirectory()as tmp:
            old,new=Path(tmp)/"in.npz",Path(tmp)/"out.npz"
            V.save(old,q=np.arange(50))
            V.copy(old,new)
            V.copy(old,new)
            self.assertEqual(V.digest(old),V.digest(new))
            with self.assertRaises(FileExistsError):V.save(old,x=np.ones(5))
            with new.open("ab")as f:f.write(b"X")
            with self.assertRaises(ValueError):V.copy(old,new)

if __name__=="__main__":unittest.main()
