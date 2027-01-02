"""Falsification fixtures for pairing, epistemic units and table generation."""
from pathlib import Path
import tempfile,sys,math
import numpy as np
import torch
from statistics565 import (paired_bootstrap,comparisons,intervals,check_metrics,average_metrics,
    pressure_tensor,bp_summary,PRESSURE,BASES,CLOCKS,SEEDS,CONDITIONS,REGIMES,ARRAYS,BPKEYS,
    RISK,PERF,expected_rows,check_partition,label,sensitivity,public_rows)
from metrics526 import pressure_metrics,bp_metrics,selected_metrics
from effects import publish
from stage import sha

def metrics():
    torch.manual_seed(78631)
    x=torch.rand(8,256,256)
    y=torch.rand_like(x)
    risk=torch.rand(len(x),1024)
    cue=torch.randn_like(x)
    p=pressure_metrics(x,y,risk,cue)
    p.update(unbounded=p['relative'],clipped=torch.zeros(len(x)))
    assert set(p)==set(PERF)|set(RISK)
    v={k:np.resize(a.numpy(),5000)for k,a in p.items()}
    check_metrics(v,dict(task='sv',track='pressure',method='separate'),'smooth2')
    try:check_metrics({**v,'riskAURC':-v['riskAURC']},dict(task='sv',track='pressure',method='lag'),'clean')
    except AssertionError:pass
    else:raise AssertionError('negative orientation was accepted')
    x[0].zero_()
    p=bp_metrics(x,y)
    p.update(selected_metrics(x-y,x,risk,cue))
    assert set(p)==set(BPKEYS)|set(RISK)
    v={k:np.resize(a.numpy(),14010)for k,a in p.items()}
    check_metrics(v,dict(task='rs',track='bp',method='global'),'bp')
    assert np.isnan(v['ssim'][0])and np.isnan(v['psnr'][0])
    print('metrics and degenerate ranges checked',flush=True)

def unit(home):
    torch.set_num_threads(1)
    metrics()
    rng=np.random.default_rng(376452)
    a=rng.normal(size=(5000,3))
    boot=paired_bootstrap(a,draws=101,seed=7654,block=7)
    j=np.random.default_rng(7654).integers(0,5000,size=(101,5000))
    assert np.allclose(boot,a[j].mean(1),rtol=1.e-11,atol=1.e-14)
    b=intervals(boot,28)
    assert (b[0]<=b[1]).all()and(b[2]<=b[3]).all()
    print('paired cluster draw identities checked',flush=True)
    # Construct a base effect that is different on the extra stresses,
    # then change one of the six training-seed and array signs.
    q=rng.uniform(.5,1.,size=40)
    m={}
    for clock in CLOCKS:
        for method in BASES:
            for seed in SEEDS:
                for t in ARRAYS:
                    for k in CONDITIONS:
                        delta=0.
                        if method=='separate':delta=-.2 if k in REGIMES else 3.
                        elif method=='combined':delta=-.1 if seed!=SEEDS[2]or t=='sv'else .22
                        m[clock,method,seed,t,k]={name:q+delta for name in (*PERF,*RISK)}
    T=pressure_tensor(m,n=40)
    r=comparisons(T,draws=2000)
    assert len(r)==28
    for row in r:
        if row['baseline']!='original':continue
        if row['method']=='separate':
            assert abs(row['delta']+.2)<1.e-11 and row['stable']and row['objects_better']==40
        elif row['method']=='combined':
            assert row['wins_array_seed']==5 and row['benefit']==1 and not row['stable']
    assert len(average_metrics(m))==48
    ss=sensitivity(T)
    assert len(ss)==672
    assert all(r['rank']==8 for r in ss if r['method']=='separate'and r['subset']=='extras_only')
    assert all(r['rank']==1 for r in ss if r['method']=='separate'and r['subset']=='primary')
    assert len(public_rows(m,PERF))==864
    print('extras, averaging, stability and rank checks passed',flush=True)
    subjects=check_partition(home)
    q={}
    for r in expected_rows(home).values():
        if r['track']!='bp':continue
        t=r['task']
        effect=np.array([-.2,-.2,-.2,-.2,.3])
        if t in subjects:
            v=np.ones(len(subjects[t]))
            if r['method']=='global':v+=effect[subjects[t]-9]
        else:
            v=np.ones(5000)
            if r['method']=='global':v*=.9
        pair=(r['clock'],label(r),r['seed'],t)
        assert pair not in q
        q[pair]={k:v for k in BPKEYS}
    assert len(q)==124
    img,pairs=bp_summary(q,subjects,draws=101)
    assert len(img)==60 and len(pairs)==24
    for r in pairs:
        assert abs(r['delta_rmse']+.1)<1.e-10 and r['seeds_won']==3
        if r['task'] in subjects:
            assert r['units_won']==4 and r['reference_units']==5 and r['upper']==''
            assert abs(r['leave_one_max']+.075)<1e-10 and abs(r['leave_one_min']+.2)<1e-10
        else:
            assert r['units_won']==5000 and abs(r['upper']+.1)<1e-10
    with tempfile.TemporaryDirectory()as d:
        dst=Path(d)
        for i,v in enumerate([img,pairs,ss,public_rows(q,BPKEYS),comparisons(T,draws=200)]):
            publish(dst/f'{i}.csv',v)
    print('held-out partition membership and synthetic participant summaries checked',flush=True)

if __name__=='__main__':unit(Path(sys.argv[1]))
