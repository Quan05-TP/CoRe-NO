"""Aggregate and check development scores from both clocks and both arrays."""
from pathlib import Path
import numpy as np
import sys,json,collections
from effects import publish
from stage import sha
from profiles512 import REGIMES

def pressure(root,folders,dest,expected,seed):
    rows=[]
    record={}
    for folder in folders:
        for p in sorted((root/folder).glob('s*.json')):
            r=json.loads(p.read_bytes())
            assert r['weights']==sha(p.with_suffix('.pt')) and r['outputs']==sha(p.with_suffix('.npz'))
            task,arm=r['task'],r['arm']
            assert r['seed']==seed and r['batch']==16
            assert (task,arm)not in record
            terms=['relative','gradient','foreground','cell','risk50','detail50','riskAURC','energyAURC']
            with np.load(p.with_suffix('.npz'))as f:
                for k in REGIMES:
                    d={a:r[a]for a in ('task','arm','seed','steps','train','setup','parameters')}
                    d['kind']=k
                    for metric in terms:
                        v=f[k+'__'+metric].astype(float)
                        assert v.shape==(1000,)and np.isfinite(v).all()
                        d[metric]=float(v.mean())
                        assert abs(d[metric]-r['scores'][k][metric])<.000001
                    rows.append(d)
            record[task,arm]=r
    assert len(record)==expected and len(rows)==expected*7
    assert {b for a,b in record if a=='sv'}=={b for a,b in record if a=='sm'}
    publish(root/dest,rows)
    arms=sorted({v['arm']for v in rows})
    for subset in ('sv','sm','joint'):
        print('group',subset,flush=True)
        v=[r for r in rows if subset in (r['task'],'joint')]
        def best(r):
            return min(s['relative']for s in v if (s['task'],s['kind'])==(r['task'],r['kind']))
        for arm in arms:
            s=[r for r in v if r['arm']==arm]
            vals=[round(float(np.mean([r[k]for r in s])),6) for k in ('relative','gradient','risk50')]
            err=[round(float(np.mean([r['relative'] for r in s if r['kind']==kind])),6)for kind in REGIMES]
            print('method',arm,*vals,sum(r['relative']==best(r)for r in s),err,flush=True)

def bp(root,folders,dest,expected):
    rows=[]
    keys=set()
    for folder in folders:
        for p in sorted((root/folder).glob('*.json')):
            r=json.loads(p.read_bytes())
            assert r['weights']==sha(p.with_suffix('.pt'))and r['outputs']==sha(p.with_suffix('.npz'))
            assert r['batch']==16 and r['seed']==813729 and r['seconds']==1560
            task=r['task']
            key=(task,r['method'],r['recipe'])
            assert key not in keys
            keys.add(key)
            base=root/'cache'/task
            assert r['source']==[json.loads((base/s/(f+'.json')).read_bytes())['sha256']
                     for s in ('train','val')for f in ('sparse','dense')]
            path=base/'val'/'dense.npy'
            assert r['source'][-1]==sha(path)
            target=np.load(path,mmap_mode='r')
            with np.load(p.with_suffix('.npz'))as f:
                x=f['pred']
                n=1000 if task[0]=='s' else 2802
                assert x.shape==target.shape==(n,256,256)
                errors=[]
                for i in range(0,n,80):
                    e=x[i:i+80].astype(float)-target[i:i+80]
                    errors.append(np.stack((np.sqrt((e*e).mean((1,2))),np.abs(e).mean((1,2))),1))
                a=np.concatenate(errors)
                assert np.isfinite(a).all() and np.allclose(a[:,0],f['rmse'],rtol=.00001)
                assert abs(a[:,0].mean()-r['rmse'])<1.e-7
            q={k:r[k]for k in ('task','method','recipe','seed','parameters','steps','train','inference','weights')}
            q.update(rmse=float(a[:,0].mean()),mae=float(a[:,1].mean()))
            print(*key,r['steps'],q['rmse'],flush=True)
            rows.append(q)
    assert len(keys)==expected
    publish(root/dest,rows)

if __name__=='__main__':
    root=Path(sys.argv[1])
    for what in sys.argv[2:]:
        if what=='iterative':
            pressure(root,['rival','rival2','rerun1','rerun2'],'rival/all.csv',16,217903)
        elif what=='omni':
            bp(root,['omni16'],'omni16/all.csv',8)
        elif what=='bp':
            bp(root,['omni16','bpfirst','bpsecond'],'bpsecond/all.csv',24)
        elif what=='first':
            pressure(root,['benefit1'],'benefit1/all.csv',8,241789)
        elif what=='second':
            pressure(root,['benefit1','benefit2'],'benefit2/all.csv',16,241789)
        elif what=='third':
            pressure(root,['benefit1','benefit2','benefit3'],'benefit3/all.csv',24,241789)
        else:raise ValueError(what)
