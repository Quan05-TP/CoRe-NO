"""Synthetic SC fixtures. No data download, CFD archive or test labels."""
from pathlib import Path
import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from . import public_new as p


class TestSC(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        ready = self.root/'ready'
        ready.mkdir()
        self.ready = ready
        env = patch.dict(os.environ,dict(UNIFIED_SC_ROOT=str(ready)))
        env.start()
        self.addCleanup(env.stop)
        rng = np.random.default_rng(7)
        xy = rng.random((2000,2)).astype('f')
        drivers = rng.uniform(1,2,size=(5000,102)).astype('f')
        drivers[:,:100] *= 3.e5
        drivers[:,-2] *= 360
        drivers[:,-1] *= 3
        np.savez(ready/'drivers.npz',q=xy,dev=drivers[:4000],held=drivers[4000:])
        for split in ('train','val'):
            ids = p._sites(xy,split,p._cases(split)[:6])
            np.savez(ready/(split+'.npz'),ids=ids,rise=rng.normal(size=ids.shape).astype('f'))

    def test_panels(self):
        groups = set()
        for split in p.SPLITS:
            qn = 80 if split=='train' else 144
            packet = p.inputs('SC',split,71,6)
            self.assertEqual(set(packet),{'x','q','w','f','group'})
            self.assertEqual(packet['x'].shape,(6,100,5))
            self.assertEqual(packet['f'].shape,(6,qn,6))
            self.assertEqual(packet['q'].shape,(6,qn,2))
            np.testing.assert_allclose(packet['w'].sum(1),1.,rtol=1.e-6)
            self.assertFalse(groups.intersection(packet['group']))
            groups.update(packet['group'])
            core = np.max(np.abs(packet['q']-.5),axis=2)<1./6.
            self.assertTrue((core==(split!='train')).all())
            if split=='train':
                self.assertFalse(np.array_equal(packet['q'][0],packet['q'][1]))
            else:
                self.assertTrue((packet['q']==packet['q'][0]).all())
                self.assertEqual(len(np.unique(packet['q'][0],axis=0)),144)
            if split!='test':
                labeled = p.generate('SC',split,13,4)
                for key in packet:
                    np.testing.assert_array_equal(packet[key][:4],labeled[key])
                self.assertEqual(labeled['y'].shape,(4,qn,1))
        self.assertEqual(len(groups),18)
        self.assertFalse(set(p._cases('train')).intersection(p._cases('val')))

    def test_only_drivers(self):
        load = np.load
        def observed(path,**kwargs):
            self.assertEqual(Path(path),self.ready/'drivers.npz')
            return load(path,**kwargs)
        with patch.object(np,'load',side_effect=observed):
            for split in p.SPLITS:
                p.inputs('SC',split,0,4)

    def test_energy_linearity(self):
        b = p.inputs('SC','train',13,4)
        doubled = b['x'].copy()
        doubled[:,:,2] *= 2.
        np.testing.assert_allclose(p._features(doubled,b['q']),2*b['f'])
        doubled[:,:,4] *= 2.
        np.testing.assert_allclose(p._features(doubled,b['q']),b['f'])
        doubled[:,:,2] = 0.
        self.assertFalse(p._features(doubled,b['q']).any())

    def test_invalid_panels(self):
        for args in [('Other','train',13,2),('SC','test',13,1001),('SC','val',13,801),
                     ('SC','train',-2,4),('SC','train',13,0)]:
            with self.assertRaises(ValueError):
                p.inputs(*args)
        np.savez(self.ready/'train.npz',ids=np.ones((3,80)),rise=np.zeros((3,80)))
        with self.assertRaises(ValueError):
            p.generate('SC','train',13,2)


if __name__=='__main__':
    unittest.main()
