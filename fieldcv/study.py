"""One CPU thread. Repeated, paired reference draws. Development splits only."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'

import argparse, json, time, hashlib, platform
from pathlib import Path
import numpy as np
from .data import load
from .kernel import predict


def error(est,y,w,scale,groups):
    loss=np.sqrt((np.square((est-y)/scale).mean(2)*w).sum(1))
    _,idx=np.unique(groups,return_inverse=True)
    avg=np.bincount(idx,loss)/np.bincount(idx)
    if not np.isfinite(avg).all():
        raise FloatingPointError('nonfinite result')
    return float(avg.mean()),avg.tolist()


def one(config,task,seed,n,sites):
    s,z,y,sd,g=load(task,config.root,config.po_root,seed,n)
    for d in [s,z]:
        if d['sy'].shape[1]:
            allowed=np.zeros(d['sy'].shape[1],bool)
            if sites:
                allowed[::len(allowed)//sites]=True
            d['sy'][:,~allowed]=np.nan
    order=np.random.default_rng([seed,n,sites]).permutation(config.arms)
    for a in order:
        start=time.perf_counter()
        est,diag=predict(s,z,a,sites)
        dt=time.perf_counter()-start
        avg,bygroup=error(est,y,z['w'],sd,g)
        yield dict(task=task,n=n,sites=sites,seed=seed,arm=str(a),rmse=avg,
                   seconds=dt,within_cap=dt<=config.cap,groups=bygroup,**diag)


def main():
    p=argparse.ArgumentParser()
    for k in ('root','po-root','out'):
        p.add_argument('--'+k,required=True,type=Path)
    p.add_argument('--tasks',nargs='+',default=['HX','LDC','Lake','AR','PO'])
    p.add_argument('--arms',nargs='+',default=['legacy','global','channel','contrast'])
    p.add_argument('--seeds',type=int,nargs='+',default=[129,13,29,47,71,101])
    p.add_argument('--counts',type=int,nargs='+',default=[16,48])
    p.add_argument('--cap',type=float,default=12.)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    def code():
        return {k:hashlib.sha256(Path(__file__).with_name(k).read_bytes()).hexdigest()
                for k in ['kernel.py','data.py','study.py']}
    pinned=code()
    (a.out/'plan.json').write_text(json.dumps(dict(code=pinned,python=platform.python_version(),
        numpy=np.__version__,**{k:v for k,v in vars(a).items() if not isinstance(v,Path)}),indent=2))
    with (a.out/'rows.jsonl').open('x') as f:
        for task in a.tasks:
            for seed in a.seeds:
                for n in a.counts:
                    for sites in ([0,16] if task=='AR' else [0]):
                        r=list(one(a,task,seed,n,sites))
                        for row in r:
                            f.write(json.dumps(row,allow_nan=False)+'\n')
                        f.flush()
                        print(task,seed,n,sites,*(f"{k['arm']}={k['rmse']:.6g}/{k['seconds']:.3f}" for k in r),flush=True)
    if pinned!=code():
        raise RuntimeError('source changed')
    (a.out/'complete').write_text('ok')


if __name__=='__main__':
    main()
