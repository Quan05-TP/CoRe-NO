"""Verify all development results on the cluster. Aggregate only after pairing."""
from pathlib import Path
import json,sys
import numpy as np
from stage import sha
from effects import publish
from profiles512 import REGIMES
from structure514 import ARMS

def direct(root):
    rows=[]
    for task,start in (('sv',0),('sm',4)):
        parts={}
        for j in range(4):
            p=root/'direct'/('paired%d.npz'%(start+j))
            meta=json.loads(p.with_suffix('.json').read_bytes())
            assert meta['sha256']==sha(p) and meta['task']==task
            with np.load(p) as t:
                assert np.array_equal(t['ids'],np.arange(j,1000,4))
                for k in t.files:
                    if k=='ids':continue
                    v=t[k]
                    assert v.shape==(250,3) and np.isfinite(v).all()
                    parts.setdefault(k,np.zeros((1000,3)))[j::4]=v
        for a in REGIMES:
            for b in ('untouched','sector','smooth','free','profile','complex10','complex200','refine'):
                z=parts[a+'_'+b]
                w,e,g=z.astype(float).mean(0)
                d=z[:,1]-parts[a+'_free'][:,1]
                rows.append(dict(task=task,condition=a,controller=b,wave=w,error=e,gradient=g,
                                 versus_free=d.mean(),win_free=(d<0).mean(),q95=np.quantile(z[:,1],.95)))
            print(task,a,' '.join('%s %.5f'%(r['controller'],r['error']) for r in rows[-8:]))
        assert len(parts)==56
    publish(root/'direct'/'paired.csv',rows)

def images(root):
    rows=[]
    for where,cap in (('image2',930),('longer',1500)):
        for task in ('sv','sm'):
            target=np.load(root/'cache'/task/'val'/'dense.npy',mmap_mode='r')
            for f in sorted((root/where).glob(task+'_*.json')):
                cfg=json.loads(f.read_bytes())
                assert cfg['outputs']==sha(f.with_suffix('.npz'))
                assert cfg['weights']==sha(f.with_suffix('.pt'))
                assert cfg['seconds']==cap and cfg['batch']==16
                with np.load(f.with_suffix('.npz'))as t:
                    assert t['pred'].shape==target.shape
                    e=(t['pred']-target).astype(float)
                    err=np.mean(np.sqrt(np.mean(e*e,(1,2))))
                    assert abs(err-cfg['rmse'])<1.e-6
                rows.append({k:cfg[k]for k in ('task','method','recipe','seed','parameters','steps','train',
                       'inference','rmse','weights')})
    assert len(rows)==16
    publish(root/'longer'/'bp.csv',rows)

def neural(root):
    rows=[]
    for task in ('sv','sm'):
        records={}
        for d in ('screen','factor'):
            for f in sorted((root/d).glob(task+'_*.json')):
                rec=json.loads(f.read_bytes())
                assert rec['outputs']==sha(f.with_suffix('.npz')) and rec['weights']==sha(f.with_suffix('.pt'))
                assert rec['steps']==13000 and rec['seed']==217903 and rec['batch']==16
                assert rec['arm'] not in records
                with np.load(f.with_suffix('.npz')) as t:
                    m={k:t[k] for k in t.files}
                assert all(len(v)==1000 and np.isfinite(v).all() for v in m.values())
                records[rec['arm']]=rec,m
        assert set(records)==set(ARMS) and len({v[0]['parameters'] for v in records.values()})==1
        for kind in REGIMES:
            for arm in ARMS:
                rec,m=records[arm]
                r={k:rec[k] for k in ('task','arm','train','setup','parameters')}
                r.update(kind=kind)
                for k in ('relative','gradient','foreground','cell','risk50','energy50','change50',
                          'detail50','oracle50','riskAURC','energyAURC'):
                    r[k]=float(m[kind+'__'+k].astype(float).mean())
                    assert abs(r[k]-rec['scores'][kind][k])<1.e-6
                rows.append(r)
            print(task,kind,' '.join('%s %.6f'%(v['arm'],v['relative']) for v in rows[-8:]))
    publish(root/'factor'/'screen.csv',rows)

if __name__=='__main__':
    root=Path(sys.argv[1])
    for action in sys.argv[2:]:{'images':images,'direct':direct,'neural':neural}[action](root)
