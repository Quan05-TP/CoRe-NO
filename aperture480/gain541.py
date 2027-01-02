"""Diagnostic oracle for BP-only validation, no predictor or test references.

Separate bounded clipping alone from a fitted positive gain. The exact
least-squares gain for the unprojected image is complemented by bounded
piecewise searches using only a fixed menu. Never use these values for
the submitted images. Each assertion rechecks a cached validation prediction.
"""
from pathlib import Path
import json,sys
import numpy as np
from stage import sha
from effects import publish

def diagnostic(p,y):
    p=p.astype(np.float64)
    y=y.astype(np.float64)
    m=lambda z:np.mean(z,(1,2))
    err=lambda z:np.sqrt(m((z-y)**2))
    a=np.maximum(0.,m(p*y)/np.maximum(1.e-14,m(p*p)))
    base=err(p)
    clipped=err(np.clip(p,-.2,1.))
    adjusted=err(p*a[:,None,None])
    assert np.all(adjusted<=base+1.e-10)
    best=clipped.copy()
    for scale in (a,1.+1.15*(a-1.),1.+1.35*(a-1.)):
        best=np.minimum(best,err(np.clip(p*np.maximum(scale,0.)[:,None,None],-.2,1.)))
    gap=clipped-best
    assert (gap>=0.).all()
    return dict(raw=base,clipped=clipped,oracle=adjusted,attainable=best,amp_error=np.abs(a-1.),
                peak=p.max((1,2)),conditional_gap=gap)

def run(root):
    home=root.parent
    rows=[]
    for task in ('sv','sm','rs','rm'):
        p=home/'cache'/task/'val'/'dense.npy'
        assert sha(p)==json.loads(p.with_suffix('.json').read_bytes())['sha256']
        y=np.load(p,mmap_mode='r')
        for folder,arm in [('bpgroup1','stack'),('bpgroup2','deep'),('bpgroup2','latent')]:
            cfg=home/folder/f'{task}_{arm}_358147.json'
            meta=json.loads(cfg.read_bytes())
            a=cfg.with_suffix('.npz')
            assert meta['outputs']==sha(a)
            with np.load(a)as f:pred=f['pred']
            assert len(pred)==len(y)==(1000 if task.startswith('s')else 2802)
            agg=[diagnostic(pred[i:i+36],y[i:i+36])for i in range(0,len(y),36)]
            r={k:float(np.concatenate([q[k]for q in agg]).mean())for k in agg[0]}
            assert abs(r['raw']-meta['rmse'])<1.e-6
            r['fraction']=r['conditional_gap']/r['clipped']
            rows.append(dict(arm=arm,task=task,n=len(y),**r))
            print(task,arm,'possible',round(r['fraction'],5),flush=True)
            del pred
    publish(root/'gain.csv',rows)

if __name__=='__main__':run(Path(sys.argv[1]))
