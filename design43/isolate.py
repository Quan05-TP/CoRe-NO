"""On the curator side, split new role 2 draws at creation.

The predictors will only receive a shuffled subset of the 355 reports.
This code is not part of the training archive.
"""
import numpy as np
import io
from . import waves,records as R,protocol as A


def array(a):
    with io.BytesIO()as b:
        np.save(b,np.ascontiguousarray(a),allow_pickle=False)
        return b.getvalue()


def generate(base):
    src=base/"physics"
    path=base/"simulated"
    proof={}
    x,m=waves.load(src,2)
    assert x.shape==(3456,371)and m.shape==(3456,6)
    for i,k in enumerate(A.PANELS[7:]):
        keep=(3*m[:,0]+m[:,1])==i
        y=x[keep]
        assert y.shape==(576,371)
        assert np.array_equal(np.unique(m[keep,3]),np.arange(A.GROUPS[i+7]))
        code=("heat" if i<3 else "waves")+"_2_"+str(i%3)+"_0.npz"
        s=dict(archive=code,source=R.checksum(src/code),labels=m[keep].tolist())
        for f,v in [("report",y[:,:355]),("sealed",y[:,355:])]:
            p=path/f/(k+".npy")
            p.parent.mkdir(exist_ok=True,parents=True)
            R.put(p,array(v))
            s[f]=R.checksum(p)
        target=path/"manifest"/(k+".json")
        target.parent.mkdir(exist_ok=True,parents=True)
        R.put(target,R.encode(s))
        proof[k]=R.checksum(target)
    assert sum(A.SIZES[7:])==len(x)
    return proof
