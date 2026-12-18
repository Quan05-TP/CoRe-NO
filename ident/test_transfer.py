"""Source-only transfer fixtures with no real data or archive access."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from . import panels,transfer as t


def _raw(layout,n=4):
    mask = panels.sensor(layout)
    a = np.zeros((n,3,20,20),'f8')
    a[:,1:] = mask
    values = np.linspace(-1.,1.,mask.sum())
    values = (values-values.mean())/values.std()
    a[:,0,mask] = 17.+np.arange(n)[:,None]*5.+(2.+np.arange(n)[:,None])*values
    return a


def _write(folder,layout,task,n,index,reverse=False):
    mask = panels.sensor(layout)
    raw = _raw(layout,n)
    mean = np.arange(400).reshape(20,20).astype('f4')/128
    scale = np.float64(4.)
    x = raw.copy()
    x[:,0,mask] = (raw[:,0,mask]-mean[mask])/scale
    center = 17.+np.arange(n)[:,None]*5.+(2.+np.arange(n)[:,None])*index
    y = (center-mean[panels.CORE])/scale
    group = np.array([f'{task}-{i}' for i in range(n)])
    j = slice(None,None,-1 if reverse else 1)
    np.savez(folder/(task+'.train.npz'),x=x[j].astype('f4'),y=y[j].astype('f4'),
             group=group[j],mean=mean,scale=scale)


class Transfer(unittest.TestCase):
    def test_normalization_and_raw_reconstruction(self):
        for layout in ('dense','sparse'):
            sample = _raw(layout)
            mask = panels.sensor(layout)
            sample[:,0,~mask] = np.nan
            xn,mu,sd = t.views(sample)
            self.assertEqual(xn.dtype,np.float32)
            self.assertEqual(mu.shape,(len(xn),1))
            self.assertEqual(sd.shape,(len(xn),1))
            np.testing.assert_allclose(mu[:,0],17.+np.arange(len(xn))*5.)
            np.testing.assert_allclose(sd[:,0],2.+np.arange(len(xn)))
            np.testing.assert_allclose(xn[:,0,mask].mean(1),0.,atol=1.e-6)
            np.testing.assert_allclose(xn[:,0,mask].std(1),1.,atol=1.e-6)
            np.testing.assert_allclose(mu+sd*xn[:,0,mask],sample[:,0,mask],rtol=1.e-6)
            np.testing.assert_array_equal(xn[:,1:],sample[:,1:])
            self.assertFalse(xn[:,0,~mask].any())

    def test_object_isolation_and_affine_units(self):
        x = _raw('sparse',9)
        ref,mu,sd = t.views(x)
        x[1:,0] = 819.
        changed,loc,scale = t.views(x)
        np.testing.assert_array_equal(ref[:1],changed[:1])
        np.testing.assert_array_equal(loc[:1],mu[:1])
        np.testing.assert_array_equal(scale[:1],sd[:1])
        np.testing.assert_array_equal(scale[1:],1.)
        np.testing.assert_array_equal(changed[1:,0],0.)
        x = x[:1]
        x[:,0] = 9*x[:,0]-340.
        y,loc,scale = t.views(x)
        np.testing.assert_allclose(y,ref[:1],atol=1.e-6)
        np.testing.assert_allclose(loc,9*mu[:1]-340.)
        np.testing.assert_allclose(scale,9*sd[:1])

    def test_five_disjoint_folds_and_balanced_physical_recovery(self):
        self.assertEqual(len(t.FOLDS),5)
        for layout in ('dense','sparse'):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                folder = root/layout
                folder.mkdir()
                for i,name in enumerate(panels.TASKS):
                    _write(folder,layout,name,12+i,i+1)
                load = np.load
                for name,held in t.FOLDS.items():
                    eligible = [(i,k) for i,k in enumerate(panels.TASKS) if k not in held]
                    allowed = {folder/(k+'.train.npz') for _,k in eligible}
                    opened = []
                    def only_sources(path,**kwargs):
                        self.assertIn(path,allowed)
                        opened.append(path)
                        return load(path,**kwargs)
                    with patch.object(t.np,'load',side_effect=only_sources):
                        x,y = t.source(root,layout,name)
                    self.assertCountEqual(opened,allowed)
                    count = min(i+12 for i,_ in eligible)
                    self.assertEqual(x.shape,(len(eligible)*count,3,20,20))
                    self.assertEqual(y.shape,(len(x),100))
                    self.assertEqual(x.dtype,np.float32)
                    self.assertEqual(y.dtype,np.float32)
                    expected = np.tile([i+1 for i,_ in eligible],count)
                    np.testing.assert_allclose(y,np.broadcast_to(expected[:,None],y.shape),
                                               atol=1.e-5,rtol=1.e-5)
                    a,b = t.source(folder,layout,held)
                    np.testing.assert_array_equal(a,x)
                    np.testing.assert_array_equal(b,y)

    def test_no_climate_files_required_and_cap(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root/'dense'
            folder.mkdir()
            for i,name in enumerate(panels.TASKS[3:]):
                _write(folder,'dense',name,264,i+1)
            x,y = t.source(root,'dense','AIR')
            self.assertEqual(len(x),4*256)
            for i,name in enumerate(panels.TASKS[3:]):
                _write(folder,'dense',name,264,i+1,reverse=True)
            for held in ('MSLP','SST','climate'):
                a,b = t.source(root,'dense',held)
                np.testing.assert_array_equal(a,x)
                np.testing.assert_array_equal(b,y)

    def test_aligned_three_year_source_blocks(self):
        rng = np.random.default_rng(823)
        months = [f'{year}-{m:02d}' for year in range(1979,2003) for m in range(1,13)]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root/'sparse'
            folder.mkdir()
            for task in panels.CLIMATE:
                names = np.array([task+'-'+month for month in months])
                order = rng.permutation(len(names))
                x = _raw('sparse',len(names))
                y = 17.+np.arange(len(names))*5.+(2.+np.arange(len(names)))*np.arange(len(names))
                np.savez(folder/(task+'.train.npz'), x=x[order], group=names[order],
                         y=np.repeat(y[order,None],100,axis=1),
                         mean=np.zeros((20,20)), scale=1.)
            for count in (256,131):
                for task in ('Acoustic','RB','CFD'):
                    _write(folder,'sparse',task,count,0)
                _,y = t.source(root,'sparse','Solid')
                per = count-count%8
                dates = t.calendar_order(per)
                self.assertEqual(len(set(dates)),per)
                for i,block in enumerate(np.array(dates).reshape(8,-1)):
                    self.assertTrue(all((int(m[:4])-1979)//3 == i for m in block))
                expected = np.array([months.index(d) for d in dates])
                seen = y.reshape(per,6,100)[:,:3,0]
                np.testing.assert_allclose(seen,np.broadcast_to(expected[:,None],seen.shape),atol=1.e-4)
                self.assertTrue(all(m[:4] < '2000' for m in dates[:7*per//8]))
                self.assertTrue(all(m[:4] >= '2000' for m in dates[7*per//8:]))
        with self.assertRaisesRegex(ValueError,'calendar'):
            t._ordering('AIR',np.array(['AIR-1979-01','AIR-2000-03']))

    def test_reject_bad_masks_fields_and_partial_families(self):
        x = _raw('dense')
        x[0,0,0,0] = np.inf
        with self.assertRaises(ValueError):
            t.views(x)
        x = _raw('sparse')
        x[:,1,6,6] = 1.
        with self.assertRaises(ValueError):
            t.views(x)
        for key in ('Unknown',('AIR','MSLP'),('RB','Solid'),()):
            with self.assertRaises(ValueError):
                t.source('missing','dense',key)


if __name__=='__main__':
    unittest.main()
