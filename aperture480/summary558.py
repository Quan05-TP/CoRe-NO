"""Pilot bank and per-condition audits. Training and validation exclusively."""
import json,sys
from pathlib import Path
import numpy as np
from stage import sha
from effects import publish
from evidence551 import BANK,UNION,LEVELS,VIEWS
from profiles512 import REGIMES
from use552 import COMMON

def read(p):return json.loads(p.read_bytes())

def calibration(root,name):
    assert name in (BANK,UNION)
    basedir=root/name
    result=[]
    for task in ('sv','sm'):
        first=0 if task=='sv' else 4
        meta=[read(basedir/f'slot{s}.json')for s in range(first,first+4)]
        assert all(a['task']==task for a in meta)
        levels=list(LEVELS) if name==BANK else ['orbit']
        total=sum(float(a['seconds'])for a in meta)
        for kind in ('expanded',*REGIMES):
            arr=[read(basedir/task/kind/str(j)/'done.json') for j in range(4)]
            for j,r in enumerate(arr):
                assert (r['levels'],r['kind'],r['task'],r['shard'])==(levels,kind,task,j)
                assert r['split']==('train' if kind=='expanded'else 'val')
                assert r['context']['fold']==(j if kind=='expanded'else 4)
                assert r['context']['donors']==(10500 if kind=='expanded'else 14000)
                assert r['rows']==(3500 if kind=='expanded' else 250)
                assert sum(r['routes'])==r['rows']
                assert r==next(row['state']for row in meta[j]['rows']if row['state']['kind']==kind)
            df=arr[0]['context']['df']
            assert all(r['context']['df']==df for r in arr)
            total_routes=np.asarray([r['routes'] for r in arr]).sum(0)
            assert len(df)==len(total_routes) and df[0]==0 and df[-1]==63
            waves=np.asarray([r['wave']for r in arr]).mean(0)
            assert len(waves)==len(levels) and np.isfinite(waves).all()
            gates=np.asarray([r['gate']for r in arr]).mean(0)
            assert np.isfinite(gates).all()
            for level,wave in zip(levels,waves):
                row=dict(bank=name,task=task,kind=kind,level=level,
                         samples=int(total_routes.sum()),relative_wave=float(wave),
                         proposal_dimensions='|'.join(map(str,df)),
                         proposal_counts='|'.join(map(str,total_routes)),
                         gate='|'.join(str(round(float(v),8))for v in gates),
                         prior=sum(r['prior']for r in arr),imaging=sum(r['imaging']for r in arr),
                         total_task_worker_seconds=total)
                result.append(row)
        print(name,task,round(total,3),'s worker sum',flush=True)
    publish(basedir/'audit.csv',result)

def study(root):
    keys=('relative','gradient','foreground','cell','risk50','detail50','riskAURC','energyAURC')
    result=[]
    arrays={}
    for view in (COMMON,*VIEWS):
        for task in ('sv','sm'):
            p=root/('study552_'+view)/f'{task}_full-lpd_524957.json'
            s=read(p)
            assert s['weights']==sha(p.with_suffix('.pt'))and s['outputs']==sha(p.with_suffix('.npz'))
            assert (s['arm'],s['bank'],s['task'],s['steps'],s['batch'],s['seed'])==('full-lpd',view,task,11000,16,524957)
            with np.load(p.with_suffix('.npz'),allow_pickle=False)as z:
                for kind in REGIMES:
                    row={k:s[k] for k in ('arm','task','seed','steps','train','setup','parameters','bank')}
                    row['kind']=kind
                    for k in keys:
                        v=z[kind+'__'+k].astype(float)
                        assert v.shape==(1000,) and np.isfinite(v).all()
                        row[k]=float(v.mean())
                        assert abs(row[k]-s['scores'][kind][k])<1.e-6
                        arrays[view,task,kind,k]=v
                    result.append(row)
            print(view,task,*[round(float(np.mean([arrays[view,task,q,k]for q in REGIMES])),7)
                              for k in ('relative','gradient','riskAURC')],flush=True)
        v=np.stack([arrays[view,t,k,'relative'] for t in ('sv','sm')for k in REGIMES])
        orig=np.stack([arrays[COMMON,t,k,'relative'] for t in ('sv','sm')for k in REGIMES])
        print('joint',view,round(float(v.mean()),7),round(100.*(1-v.mean()/orig.mean()),3),
              'wins',int((v.mean(1)<orig.mean(1)).sum()),int((v.mean(0)<orig.mean(0)).sum()),flush=True)
    assert len(result)==56
    publish(root/'study552'/'audit.csv',result)

if __name__=='__main__':
    root=Path(sys.argv[1])
    for name in sys.argv[2:]:
        if name=='pilot':study(root)
        else:calibration(root,name)
