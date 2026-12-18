"""Synthetic range and trajectory tests. No network or real labels needed."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from chronos import download as d


def _template(src, task):
    parts = {"task": task, "source": {}, "splits": {}}
    if task=="CFD":
        ids = sorted(range(10000),key=lambda i:d.grid._sha(f"grid-v1|CFD|{i}".encode()))
        for split,first,count in zip(d.grid.PARTS,(0,768,896),(768,128,256)):
            groups = [f"CFD-{i:05d}" for i in ids[first:first+count]]
            parts["splits"][split] = dict(ranges_sha256=dict.fromkeys(groups))
    else:
        parts["source"].update(revision=d.grid.WELL[task][1],files={})
        for split,sub,n in zip(d.grid.PARTS,("train","valid","test"),(256,64,128)):
            repo=d.grid.WELL[task][0]
            if task=="RB":
                stems = [f"{repo}_Rayleigh_1e{ra}_Prandtl_{pr}" for ra in range(6,11)
                         for pr in ("1e-1","2e-1","5e-1","1","2","5","10")]
                rows = 40 if split=="train" else 5
            else:
                nums = {"train":range(8),"val":range(32,36),"test":range(36,40)}[split]
                stems = [f"{repo}_chunk_{j}" for j in nums]
                rows = 100
            ids = sorted(((s,i) for s in stems for i in range(rows)),
                         key=lambda item:d.grid._sha(f"grid-v1|{task}|{sub}|{item}".encode()))
            groups = [f"{task}-{sub}-{s}-{i:03d}" for s,i in ids[:n]]
            parts["splits"][split] = dict(ranges_sha256=dict.fromkeys(groups))
    (src/(task+".source.json")).write_text(json.dumps(parts))
    return {g for v in parts["splits"].values() for g in v["ranges_sha256"]}


def _fake_file(path, mode):
    class MockFile:
        def __enter__(self):
            return self

        def __exit__(self,*args):
            pass

        def __getitem__(self,key):
            kind,split = path.getvalue().decode().split("/")
            if kind=="Acoustic":
                dims = (100,100,256,256)
            else:
                dims = (40 if split=="train" else 5,200,512,128)
            if key=="t1_fields/velocity":
                dims += (2,)
            if key.startswith("dimensions/"):
                dims = (512 if key.endswith("x") else 128,)
            return type("Dataset",(),dict(shape=dims,dtype=np.dtype("<f4"),chunks=None,
                        id=type("Info",(),dict(get_offset=lambda:65536))))
    return MockFile()


def _fake_range(url,start,size,total,path,expected=None):
    if url==d.grid.CFD:
        return b""
    kind = "Acoustic" if "acoustic" in url else "RB"
    raw = (kind+"/"+url.split("/")[-2]).encode()
    path.write_bytes(raw)
    return raw


class Download(unittest.TestCase):
    def test_plans_and_prior_exclusions(self):
        with TemporaryDirectory() as tmp, patch.object(d.grid,"_range",_fake_range), \
                patch("h5py.File", _fake_file):
            p=Path(tmp)
            for t in ("CFD","Acoustic","RB"):
                previous=_template(p,t)
                meta,jobs=d._plan(p,p/"new",t,2,"hf-mirror.com")
                self.assertEqual([len(v) for v in jobs.values()],list(d.COUNTS[t]))
                selected=[j[-1] for a in jobs.values() for j in a]
                self.assertTrue(previous.isdisjoint(selected))
                self.assertEqual(len(selected),len(set(selected)))
                for g in selected:
                    self.assertNotIn(g.rsplit("-",1)[0].split("Rayleigh_")[-1],d.PILOT)
                    url,start,size,total,shape=d.crossfield._range_plan(meta,g)
                    self.assertLessEqual(start+size,total)
                    self.assertEqual(len(shape),2)
                if t=="RB":
                    self.assertEqual(len({j[-1].rsplit("-",1)[0] for j in jobs["test"]}),17)
                    for j in jobs["test"]:
                        self.assertNotIn(j[-1].rsplit("-",1)[0].split("Rayleigh_")[-1], d.EARLY_TEST)
                    _,legacy=d._plan(p,p/"pilot",t,2,"hf-mirror.com",True)
                    self.assertGreater(len(set(j[-1] for j in legacy["test"])-set(selected)),0)

    def test_mask_before_pool_and_temporal_offsets(self):
        for task,shape in (("RB",(512,128)), ("Acoustic",(256,256)), ("CFD",(128,128))):
            h,w=shape
            size=h*w*4
            anchor=1234+d.FRAMES[task][2]*size
            def raw(url,start,amount,total,path):
                first=(start-1234)//size
                a=np.arange(first,first+amount//size,dtype="<f4")[:,None,None]
                z=np.broadcast_to(a,(len(a),h,w)).copy()
                z[:,h//4:3*h//4,w//4:3*w//4]=np.nan
                return z.tobytes()
            with patch.object(d.grid,"_range",raw):
                x,pins=d._exterior(("url",200*size,anchor,shape,"test"),task,Path("."))
            self.assertEqual(len(pins),1 if task=="CFD" else 3)
            self.assertFalse(x[:,d.panels.CORE].any())
            np.testing.assert_array_equal(x[:,0,0],d.FRAMES[task][:3])

    def test_velocity_and_checked_replay(self):
        with TemporaryDirectory() as tmp, patch.object(d.grid,"_range",_fake_range), \
                patch("h5py.File",_fake_file), redirect_stdout(StringIO()):
            p=Path(tmp)
            _template(p,"RB")
            def observation(job,task,folder):
                x=np.full((3,20,20),float(job[-1][-3:]),"f4")
                x[:,d.panels.CORE]=0.
                return x,["a","b","c"]
            def center(meta,g,folder):
                d.crossfield._range_plan(meta,g)
                return np.full(100,meta["target_frame"],"f4"),"pin"
            out=p/"new"
            with patch.object(d,"_exterior",observation), patch.object(d.crossfield,"_target",center):
                d.compile_task(p,out,"RB")
                d.compile_task(p,out,"RBv")
                d.compile_task(p,out,"RBv")
            for split in (*d.grid.PARTS,"pilot"):
                a,b=[d.panels.read(out/f"{t}.{split}.npz") for t in ("RB","RBv")]
                self.assertEqual(set(a),{"x","y","group"})
                np.testing.assert_array_equal(a["x"],b["x"])
                np.testing.assert_array_equal(a["group"],b["group"])
                self.assertTrue((a["y"]==110).all() and (b["y"]==100).all())
            a["x"][:,0,0,0]=-10
            with self.assertRaises(ValueError):
                d._write(out/"RB.pilot.npz",a["x"],a["y"],a["group"])

    def test_reuse_skips_corrupt_partial_and_missing(self):
        with TemporaryDirectory() as tmp:
            p=Path(tmp)
            src=p/"src"
            src.mkdir()
            for name in ("ok","modified","missing"):
                path=src/(name+".bin")
                path.write_bytes(b"x")
                if name!="missing":
                    path.with_suffix(".sha256").write_text(d.grid._sha(b"x" if name=="ok" else b"y"))
            d._reuse(p/"dest",src)
            self.assertEqual([f.name for f in (p/"dest").glob("*.bin")],["ok.bin"])


if __name__=="__main__":
    unittest.main()
