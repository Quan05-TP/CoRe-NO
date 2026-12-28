from tempfile import TemporaryDirectory
import unittest
from pathlib import Path
import numpy as np
from .archive import save_trajectory, assemble, verify, saved, load, paths
from .catalogue import NAMES, GRID, PITCHES, coords, select, centers, SITES, CORE, expected
from .geometry import TEST
from .purchase import extract


class Separation(unittest.TestCase):
    def test_features(self):
        rng=np.random.default_rng(5481)
        for name in NAMES:
            w=rng.normal(size=(11,*GRID[name])).astype('f')
            t=np.arange(11,dtype=float)
            for pitch in PITCHES[name]:
                x,_,y,_=select(name,w,t,pitch,0,0)
                self.assertEqual(x.shape[2],122)
                a,b=coords(name,pitch)
                for i,center in enumerate(centers(name,pitch)):
                    masked=w.copy()
                    masked[:,a[i,-16:],b[i,-16:]]=np.nan
                    self.assertTrue(np.isfinite(masked[:,a[i,:-16],b[i,:-16]]).all())
                    if name=="Layer":continue
                    for layout in TEST:
                        u,v=extract(w[None],center,pitch,layout)
                        q=[SITES.index(pt)for pt in layout.sites()]
                        np.testing.assert_array_equal(x[i][:,q],u[0])
                        np.testing.assert_array_equal(y[i],v[0])

    def test_integrity(self):
        rng=np.random.default_rng(54316)
        with TemporaryDirectory()as folder:
            root=Path(folder)
            array=rng.normal(size=(11,256,256)).astype('f')
            for i in range(100):
                save_trajectory(root,"Inclusion",[(array,np.arange(11))],i,i,dict(fake=True))
            m=assemble(root,"Inclusion",100,maxrows=221)
            x,t=verify(root/"panels","Inclusion")
            self.assertEqual(x.shape,(expected("Inclusion"),11,122))
            self.assertEqual(t.shape,(len(x),11))
            f=root/"panels"/m["parts"][0]["file"]
            self.assertEqual(set(load(f)),{"x","t"})
            with f.open("ab")as out:out.write(b"1")
            with self.assertRaises(ValueError):verify(root/"panels","Inclusion")


if __name__=="__main__":
    unittest.main()
