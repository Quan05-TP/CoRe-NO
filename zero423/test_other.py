"""CPU-only tests. Optional release smoke checks use local files, never network."""
import json
import os
from pathlib import Path
import tempfile
import unittest
import numpy as np
if __package__:
    from . import other_data as data
else:
    import other_data as data


class OtherTests(unittest.TestCase):
    def test_lake_layout(self):
        z=np.arange(1,32,.5)
        all_layouts=set()
        for i in range(100):
            q=data.lake_layout(z,i)
            self.assertEqual(len(np.unique(q)),3)
            self.assertIn(q.tolist(),data.LAYOUTS_M.tolist())
            all_layouts.add(tuple(q))
        self.assertGreater(len(all_layouts),3)
        self.assertIsNone(data.lake_layout(np.arange(100,120),0))
        self.assertEqual(data.lake_split(230),data.lake_split(230))

    def test_alias_holdout(self):
        import pandas as pd
        sp=pd.DataFrame({"entity_id":[1,2,3,4,4,5,6,7],"group_id":range(8),"train_eligible":[True]*8,
            "is_event_holdout":[False]*8,"is_blind_holdout":[True]+[False]*7,"is_europe_holdout":[False]*8})
        ls=pd.DataFrame({"group_id":range(8),"hl_hylak_id":[10,10,20,30,30,31,32,33],"lat":[1,2,3,4,4,6,6,7],"lon":[0]*8})
        self.assertEqual(set(data.lake_groups(sp,ls,{3}).entity_id),{4,7})

    def test_splits(self):
        with tempfile.TemporaryDirectory() as t:
            def bad(p):
                for part in ("train","val","test"):
                    data.save_split(p,part,np.ones((1,1,3)),np.zeros((1,2)),np.zeros((1,1,1)),["repeated"])
                return {}
            with self.assertRaisesRegex(ValueError,"overlap"):
                data.publish(t,"LK",bad)
            self.assertFalse((Path(t)/"LK").exists())

    def test_obs(self):
        parent="rev8k-v2/poisson/low/00000"
        small=data.obs_index("U256","poisson",parent)
        self.assertEqual(small[:8].tolist(),[208,298,315,376,401,408,469,553])
        self.assertTrue(set(small)<=set(data.obs_index("U1024","poisson",parent)))
        for view in ("U256","C256","L256","G256"):
            pts=data.obs_index(view,"poisson",parent)
            self.assertEqual(len(set(pts)),256)
            self.assertTrue(all(np.isin(axis,np.arange(1,127)).all() for axis in divmod(pts,128)))
            if view=="L256":
                self.assertEqual(len(set(pts//128)),4)
        self.assertNotEqual(list(small),list(data.obs_index("U256","poisson",parent+"-new")))

    def test_air(self):
        z=np.linspace(0,2*np.pi,300,endpoint=False)
        normals=np.column_stack([np.cos(z),np.sin(z)])
        wall=normals*np.array([.5,.1])+np.array([.5,0.])
        x,r,i=data.wall_tokens(wall,normals,[40.,0.],True)
        self.assertEqual(len(np.unique(i)),16)
        self.assertTrue((x[r,7]==1).all())
        self.assertEqual(len(data.wall_tokens(wall,normals,[40.,0.],False)[2]),0)
        xyz=np.random.default_rng(123).uniform([-2,-1.5],[4,1.5],(5000,2))
        a=data.source_nodes(xyz,np.zeros(5000,bool))
        self.assertEqual(len(np.unique(a)),256)
        self.assertFalse(data.air_core(xyz[a]).any())
        xy=np.array([[0.,0.],[2.,0.],[1.,-3.],[2.,4.],[0.,4.]])
        np.testing.assert_array_equal(data.air_nodes(xy,np.array([0,1,2,0,1,3,4]),np.array([3,7])),[3.,3.,1.,2.,2.])

    @unittest.skipUnless(os.environ.get("ZERO423_DIAGNOSTIC"),"no local diagnostic corpus")
    def test_obs_compiled(self):
        root=Path(os.environ["ZERO423_DIAGNOSTIC"])
        for task in data.OBS_VIEWS:
            path=root/task
            report=json.loads((path/"provenance.json").read_text(encoding="utf8"))
            self.assertTrue(report["diagnostic"])
            with np.load(path/"train.npz",allow_pickle=False) as f:
                self.assertEqual(f["x"].shape,(25,256,3))
                self.assertEqual(f["y"].shape,(25,16384,3 if task=="ON" else 1))
                ids=data.obs_index("U256",data.OBS_VIEWS[task][0],str(f["group"][0]))
                np.testing.assert_array_equal(f["q"][ids],f["x"][0,:,:2])
                if task!="ON":
                    np.testing.assert_array_equal(f["y"][0,ids,0],f["x"][0,:,2])


if __name__=="__main__":
    unittest.main()
