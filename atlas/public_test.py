"""Offline checks for sparse compilation and label isolation."""
from pathlib import Path
import tempfile
import unittest
import numpy as np
from .public import Writer
from .public_cy import cylinder_cases
from .public_olbc import boundary


def cylinder_example():
    theta=np.arange(24)*np.pi/12
    rim=np.column_stack([.25+.05*np.cos(theta),.2+.05*np.sin(theta)])
    xx,yy=np.meshgrid(np.linspace(.37,.8,20),np.linspace(.1,.3,14))
    interior=np.column_stack([xx.ravel(),yy.ravel()])
    p=np.vstack([[[0,.2],[1,.2],[.5,0],[.5,.4]],rim,interior])
    from scipy.spatial import Delaunay
    return dict(mesh_pos=p.ravel(),cells=Delaunay(p).simplices.ravel(),
                node_type=np.r_[4,5,6,6,np.full(len(rim),6),np.zeros(len(interior))],
                velocity=np.zeros((600,len(p),2)),pressure=np.zeros((600,len(p))))


class PublicTests(unittest.TestCase):
    def test_cylinder_wall_time_and_hidden_labels(self):
        d=cylinder_example()
        _,a=next(cylinder_cases(d,'train',0))
        t=a['frame']
        d['pressure'][t+1:]=1
        d['velocity'][t:,28:]=20
        d['pressure'][:,28:]=3
        _,b=next(cylinder_cases(d,'train',0))
        for k in ('x','q','sy','sx'):
            np.testing.assert_array_equal(a[k],b[k])
        self.assertTrue(np.all(b['y']==20))
        self.assertEqual(b['sy'].shape,(16,32))
        self.assertEqual(len(b['q']),64)
        d['pressure'][t,4:28]=7
        _,c=next(cylinder_cases(d,'train',0))
        self.assertTrue(np.all(c['sy'][:,-1]==7))

    def test_overlap_and_duplicate_sensor(self):
        _,a=next(cylinder_cases(cylinder_example(),'train',0))
        with tempfile.TemporaryDirectory() as tmp:
            w=Writer(Path(tmp),'CY')
            w.emit('train','a',**a)
            with self.assertRaisesRegex(ValueError,'crossed split'):
                w.emit('test','b',**a)
            a['sx'][1]=a['sx'][0]
            with self.assertRaisesRegex(ValueError,'duplicate sensor'):
                w.emit('train','c',**a)

    def test_boundary_only(self):
        raw={}
        for i,typ in enumerate(('dirichlet','neumann','robin')):
            root=f'boundaries/0/{typ}/'
            raw[root+'indices']=np.array([[[[i]]]])
            raw[root+'g']=np.array([[[[11+i]]]])
        raw['boundaries/0/robin/alpha']=np.array([[[[.25]]]])
        raw['interior/source']=np.full(5,100.)
        ids,bc=boundary(raw,0,5,1)
        np.testing.assert_array_equal(ids,[0,1,2])
        np.testing.assert_allclose(bc,[[1,0,11],[0,1,12],[.25,1,13]])


if __name__=='__main__':
    unittest.main()
