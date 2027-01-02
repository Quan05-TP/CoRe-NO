"""Validation-only audit for precomputed weights, inferred SWFD images and waveforms."""
import sys,json
from pathlib import Path
import numpy as np
from stage import sha
from effects import publish

def result(p):
    f=p.with_suffix('.json')
    r=json.loads(f.read_bytes())
    assert p.name.endswith('.npy') and sha(p)==r['sha256']
    a=np.load(p,mmap_mode='r',allow_pickle=False)
    assert list(a.shape)==r['shape']
    return a

def native(home):
    out=[]
    for task in ('sv','sm','rs','rm'):
        root=home/'cache'/task/'val'
        path=home/'native'/task/'val.npy'
        ref=result(root/'dense.npy')
        n=1000 if task.startswith('s') else 2802
        assert ref.shape==(n,256,256)
        for method,p in [('input',root/'sparse.npy'),('native',path)]:
            y=result(p)
            assert y.shape==ref.shape
            err=[]
            for j in range(0,n,96):
                e=y[j:j+96].astype('float64')-ref[j:j+96]
                err.append(np.stack([np.sqrt((e*e).mean((1,2))),np.abs(e).mean((1,2))],axis=1))
            e=np.concatenate(err)
            assert e.shape==(n,2) and np.isfinite(e).all()
            out.append(dict(task=task,method=method,count=n,rmse=float(e[:,0].mean()),
                mae=float(e[:,1].mean()),sha=json.loads(p.with_suffix('.json').read_bytes())['sha256']))
            print(task,method,*e.mean(0),flush=True)
    publish(home/'native'/'audit.csv',out)

def routes(home):
    out=[]
    for task in ('sv','sm'):
        doc=json.loads((home/'route'/(task+'.json')).read_bytes())
        assert doc['task']==task and len(doc['rows'])==7
        for row in doc['rows']:
            out.append(dict(task=task,kind=row['kind'],**row['loss'],reject=row['reject'],learned=row['learned']))
    publish(home/'route'/'audit.csv',out)

if __name__=='__main__':
    home=Path(sys.argv[1])
    routes(home)
    native(home)
