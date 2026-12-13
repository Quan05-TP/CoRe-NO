"""Offline checks for the public compilers. Uses temporary synthetic arrays only."""
from pathlib import Path
import tempfile
import unittest
import zipfile
import numpy as np
try:
    from . import public_data as p
except ImportError:
    import public_data as p


class PublicTests(unittest.TestCase):
    def test_archive_crc_and_header(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            archive=root/'data.zip'
            content=np.random.default_rng(100).bytes(60000)
            with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
                z.writestr('data/test.npy',content)
            with zipfile.ZipFile(archive) as z:
                member=z.infolist()[0]
            raw=archive.read_bytes()
            pieces=[]
            for i in range(0,len(raw),4096):
                part=root/str(i)
                part.write_bytes(raw[i:i+4096])
                pieces.append(part)
            p.unpack(root/'result',member,pieces)
            self.assertEqual((root/'result').read_bytes(),content)
            pieces[1].write_bytes(b'\xff'*4096)
            with self.assertRaises((ValueError,p.zlib.error)):
                p.unpack(root/'corrupted',member,pieces)
            self.assertFalse((root/'corrupted').exists())

    def test_mimo_isolation(self):
        rng=np.random.default_rng(10)
        with tempfile.TemporaryDirectory() as d:
            destination=Path(d)
            for family,n,layouts,channels in [('LDC',4225,['LDC','LR','LC','LDN'],3),
                                              ('HX',3977,['HX','HXN'],7)]:
                coords=rng.uniform(size=(n,2))
                y=rng.normal(size=(4,n,channels))
                x=p.tokens(rng.normal(size=(4,90 if family=='LDC' else 100)),
                           rng.normal(size=(4,2)) if family=='HX' else None)
                base=p.normalized(coords)
                fixed,core=p.sensors(base)
                np.testing.assert_array_equal(fixed,p.sensors(base,168)[0][:42])
                self.assertEqual(x.shape,(4,90,3) if family=='LDC' else (4,100,5))
                for task in layouts:
                    k={'LDC':42,'LR':42,'LC':168,'HX':40}.get(task,n)
                    p.write_mimo(destination,task,'train',x,coords,y,np.arange(3),family)
                    p.write_mimo(destination,task,'test',x,coords,y,np.array([3]),family)
                    with np.load(destination/task/'train.npz') as tr,np.load(destination/task/'test.npz') as te:
                        self.assertFalse(set(tr['group'])&set(te['group']))
                        np.testing.assert_allclose(tr['x'],x[:3])
                        np.testing.assert_allclose(te['x'],x[3:])
                        self.assertEqual(tr['y'].shape,(3,k,3 if family=='LDC' else 4))
                        if k<n:
                            self.assertTrue((np.max(abs(tr['q']-.5),axis=-1)>np.sqrt(.2)/2).all())
                            np.testing.assert_array_equal(te['q'],base[core])
                        if task=='LR':
                            self.assertFalse(np.array_equal(tr['q'][0],tr['q'][1]))
                        if family=='HX':
                            pick=core if k<n else np.arange(n)
                            np.testing.assert_allclose(te['y'][0],y[3,pick][:,[1,3,4,5]],rtol=1e-6)

    def test_rpb(self):
        self.assertEqual(p.names('RN',True)[1],'data/NavierStokes_128x128_OUT.h5')
        np.testing.assert_allclose(p.read_field(dict(input=np.ones((128,128))),'input','RN'),1)
        with self.assertRaises(ValueError):
            p.read_field(dict(input=np.ones((62,62))),'input','RP')
        for task in p.RPB:
            _,n,start,ntest=p.RPB[task]
            self.assertLessEqual(n,start)
            self.assertGreater(ntest,0)

    def test_no_empty_sensor_set(self):
        with self.assertRaises(ValueError):
            p.sensors(np.zeros((10,2)))
        with self.assertRaises(ValueError):
            p.normalized(np.ones((4,2)))

    def test_darcy_context_excludes_duplicate_inputs(self):
        # Input-only HDF5 fixture: no output field exists to guide filtering.
        import h5py
        with tempfile.TemporaryDirectory() as d:
            filename=Path(d)/'darcy.h5'
            with h5py.File(filename,'w') as f:
                for i in range(512):
                    key={42:390,15:301,342:341}.get(i,i)
                    f.create_dataset(f'sample_{i}/input',shape=(64,64),dtype='f4',fillvalue=key)
            self.assertEqual(p.unique_darcy_ids(filename),{42:390,15:301,342:341})


if __name__=='__main__':
    unittest.main()
