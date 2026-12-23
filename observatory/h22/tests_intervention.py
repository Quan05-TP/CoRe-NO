import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from hashlib import sha256
import numpy as np

from . import intervention as I,sensitivity as S,bank,tournament as T

class Confirm(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(94215)

    def test_parity_and_endpoint(self):
        y=self.rng.normal(size=(32,16))
        m=S.paired(y,y,-y,8)
        np.testing.assert_array_equal(m[:,3],0.)
        np.testing.assert_allclose(m[:,0],m[:,1])
        # Perfect at the observed polarity but copying through a reflection
        # has four times the energy of the reference as reflected error.
        u=S.paired(y,y,y,8)
        np.testing.assert_allclose(u[-3,3],4*m[0,0])
        np.testing.assert_allclose(u[-2,3],m[0,0])
        np.testing.assert_allclose(u[-1,3],m[0,0])
        np.testing.assert_allclose(u[:7,3],0.)
        # A zero forecast satisfies sign equivariance. Its skill is zero.
        z=S.paired(y,y*0.,y*0.,8)
        np.testing.assert_allclose(z[:,0],z[:,3])
        self.assertFalse(z[-1,3].any())

    def test_medium_and_source(self):
        n=16
        shape=(n,1,1,16)
        src=np.array([1.,-1.])[None,:,None,None]*self.rng.normal(size=shape)
        mat=np.array([1.,-1.])[None,None,:,None]*self.rng.normal(size=shape)
        common=self.rng.normal(size=shape)
        y=(common+src+mat+src*mat).reshape(-1,16)
        p=(common+src+0.*mat).reshape(-1,16)
        vals=S.paired(y,p,None,n)
        np.testing.assert_allclose(vals[0,0],vals[1:5,0].sum(0)/4)
        np.testing.assert_allclose(vals[2,0],4.*(mat[:,0,0]**2).mean(1))
        np.testing.assert_allclose(vals[3,0],4.*(src[:,0,0]**2).mean(1))
        np.testing.assert_allclose(vals[4,0],4.*((mat*src)[:,0,0]**2).mean(1))
        for j in (0,1,2,3):
            np.testing.assert_allclose(vals[5,j],(vals[2,j]+vals[4,j])/4,atol=1.e-14)
            np.testing.assert_allclose(vals[6,j],(vals[3,j]+vals[4,j])/4,atol=1.e-14)
        np.testing.assert_allclose(vals[[1,3],3],0.,atol=1.e-27)
        np.testing.assert_allclose(vals[[2,4,5],3],vals[[2,4,5],0])
        np.testing.assert_allclose(vals[6,3],vals[4,0]/4)
        with self.assertRaises(ValueError):S.paired(y,p,None,3)

    def test_cluster_replay(self):
        y=self.rng.normal(size=(128,16))
        s=self.rng.normal(size=(128,16))
        a=np.stack([[S.paired(y,y*w+s*0.,None,8)]*3 for w in (.9,0.,1.,-.5)])
        roster=("candidate","Hold","oracle","wrong")
        u=S.uncertainty(a,S.EFFECTS,roster,"long","dummy",64)
        d=S.summarize(a,S.EFFECTS,roster,"long","dummy")
        assert all(r["seeds_won"]==0 and r["rival"]=="oracle"for r in u)
        for k in ("advantage","gap_low","gap_high"):
            np.testing.assert_allclose([r[k]for r in u],-1.)
        np.testing.assert_allclose([r["reduction"]for r in d if r["arm"]=="Hold"],0.)
        np.testing.assert_allclose([r["reduction"]for r in d if r["arm"]=="wrong"],-125.)
        self.assertAlmostEqual(sum(r["share"] or 0. for r in d if r["arm"]=="candidate"),1.)

    def test_separate_probe(self):
        import torch
        with tempfile.TemporaryDirectory()as tmp:
            base=Path(tmp)
            path=base/"pack"
            path.mkdir()
            original=[]
            expected=[]
            for k,count in zip(I.NAMES,I.ROWS):
                fs=I.files(base/"resolved",k)
                for f in fs:
                    f.parent.mkdir(exist_ok=True,parents=True)
                    n=count//len(fs)
                    a=self.rng.normal(size=(n,124)).astype("<f4")
                    d=self.rng.normal(size=(n,500)).astype("<f4")
                    x=np.column_stack([a,d[:,bank.CENTER]])
                    np.savez(f,x=x,d=d)
                    original.append(a)
                    expected.append(d[:,bank.CENTER])
            x,doc=I.prepare(base/"resolved",path)
            np.testing.assert_array_equal(x,np.vstack(original))
            (base/"resolved"/"changes.json").write_bytes(b"fixture")
            text=json.dumps({"intervention":doc,"resolution":sha256(b"fixture").hexdigest()}).encode()
            (path/"data.json").write_bytes(text)
            receipt=dict(stock=sha256(text).hexdigest())
            probe,ys=S.responses(base/"run",receipt)
            self.assertEqual(probe.shape,(4480,124))
            self.assertEqual(sum(map(len,ys)),2432)
            np.testing.assert_array_equal(np.vstack(ys),np.vstack(expected))
            np.testing.assert_array_equal(probe[I.TOTAL:],-x[:I.ACOUSTIC])
            for mode in T.B.MODES:
                a=I.inputs(path,mode,"cpu")
                self.assertEqual(tuple(a.shape),(4480,75))
                self.assertTrue(torch.equal(a[I.TOTAL:],-a[:I.ACOUSTIC]))
            with fs[0].open("ab")as f:f.write(b"tampering")
            with self.assertRaises(ValueError):S.responses(base/"run",receipt)
            with (path/I.FILE).open("ab")as f:f.write(b"tampering")
            with self.assertRaises(ValueError):I.read(path)

    def test_hold_layout(self):
        # A Fortran-strided reduction over a gathered view need not be
        # bitwise identical to the contiguous reduction on a batch.
        y=self.rng.normal(size=(256,500))[:,bank.CENTER]
        self.assertFalse(y.flags.c_contiguous)
        hold={(m,"Hold"):np.zeros_like(y,order="C") for m in T.B.MODES}
        with patch.object(T,"controls",return_value=(hold,[])):
            loss,_,_=T.gather(None,["Hold"],np.zeros(len(y),int),y,None)
        self.assertTrue(np.isfinite(loss).all())

if __name__=="__main__":unittest.main()
