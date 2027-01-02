"""Paired summaries for a locked comparison. No model selection or ensembling.

All inference uses simulation IDs as clusters, conditioned on the three
training trials. Subject measurements are handled separately. Only summaries
are exportable. No biological, medical or clinical inference is intended.
"""
from pathlib import Path
import sys
import numpy as np
from effects import publish
from stage import sha,put
from schedule554 import CLOCKS,SEEDS,PRESSURE,BP,TASKS,read
from profiles512 import REGIMES
from challenge527 import CONDITIONS,EXTRA
from manifest559 import extras,locked,key,DESIGN,REVISION
from score533 import groups
from targets532 import authorize

CANDIDATES=('separate','combined')
ARRAYS=('sv','sm')
BASES=tuple(PRESSURE)
FAMILY=28
DRAWS=100000
BOOTSEED=891566
PERF=('relative','gradient','foreground','rmse','outside','contrast1','contrast4','contrast12','clipped','unbounded')
BPKEYS=('rmse','mae','ssim','ssim_fixed','psnr','psnr_fixed','degenerate','span')
RISK=('cell','stratified','stratified_energy','stratified_oracle')+tuple(q+s
    for q in ('risk','energy','detail','change','oracle')for s in ('50','80','AURC'))

def finite_mean(a):
    good=np.isfinite(a)
    if not good.any():return ''
    return float(a[good].mean(dtype=np.float64))

def diffpct(m,b):
    if b<=0:raise ValueError('undefined relative reduction')
    return float(100.*(1.-m/b))

def paired_bootstrap(delta,draws=DRAWS,seed=BOOTSEED,block=200):
    # Resample rows of the original paired matrix, never individual cells.
    # Multinomial counts via bincount avoids a [B,n,k] vector tensor.
    z=np.ascontiguousarray(delta,dtype=np.float64)
    assert len(z.shape)==2 and np.isfinite(z).all()
    n,k=z.shape
    rng=np.random.default_rng(seed)
    means=np.empty((draws,k),dtype=np.float64)
    for i in range(0,draws,block):
        m=min(draws-i,block)
        j=rng.integers(0,n,size=(m,n),dtype=np.int64)
        j+=n*np.arange(m)[:,None]
        counts=np.bincount(j.ravel(),minlength=m*n).reshape(m,n)
        assert (counts.sum(1)==n).all()
        means[i:i+m]=counts@z/n
    return means

def intervals(samples,family):
    p=.05/(2.*family)
    return np.quantile(samples,[p,.025,.975,1.-p],axis=0)

def expected_rows(home):
    d=locked(home)
    rows=d['bp']+d['pressure']+list(extras())
    rows.extend(dict(track='bp',task=t,folder='native',token=t+'_native',method='native',
                   seed=-1,clock='external',view='native')for t in TASKS)
    out={key(r):r for r in rows}
    assert len(rows)==len(out)==220
    return out

def records(out,root,plan):
    info,rows=authorize(root,plan)
    config=read(plan)
    assert config['design']==DESIGN and config['protocol_commit']==REVISION
    assert config['primary']==CANDIDATES[0] and config['extension']==CANDIDATES[1]
    assert config['conditions']==list(CONDITIONS)
    ref=read(root/'references'/'verified.json')
    assert ref['authorization']==info
    lookup=expected_rows(root.parent)
    assert {key(r)for r in rows}==set(lookup)
    assert len(rows)==len(lookup)
    seen=set()
    for slot in range(8):
        success=read(out/f'slot{slot}.json')
        assert success['authorization']==info
        digest=[]
        for task,kind,items in groups(rows,slot):
            for entry in items:
                r=lookup[key(entry)]
                assert task==entry['task']==r['task']
                name=(key(entry),kind)
                assert name not in seen
                seen.add(name)
                d=out/r['track']/r['folder']/r['token']
                p=d/(kind+'.npz')
                stamp=p.with_suffix('.json')
                m=read(stamp)
                assert m['params']==dict(entry=entry,kind=kind,authorization=info)
                assert m['sha256']==sha(p)
                digest.append(sha(stamp))
                with np.load(p,allow_pickle=False)as a:
                    v={k:a[k].astype(np.float64)for k in a.files}
                check_metrics(v,r,kind)
                yield r,kind,v
        assert digest==success['entries']
    assert len(seen)==988

def check_metrics(v,r,kind):
    t=r['task']
    press=r['track']=='pressure'
    keys=set(PERF if press else BPKEYS)
    if press or r['method']in ('global','stack'):keys.update(RISK)
    assert set(v)==keys,(set(v)-keys,keys-set(v))
    n=5000 if t.startswith('s')else 14010
    assert (kind in CONDITIONS if press else kind=='bp')
    for k,a in v.items():
        assert a.shape==(n,)
        ok=np.isfinite(a)
        if k in ('ssim','psnr'):
            assert ok[v['degenerate']==0].all()
        else:assert ok.all(),(k,t)
        if k not in ('ssim','psnr','ssim_fixed','psnr_fixed'):assert (a>=0.).all(),k
    if 'cell'in v:
        for s in ('50','80','AURC'):
            for name in ('risk','energy','detail','change'):
                assert (v['oracle'+s]<=v[name+s]+2.e-6).all()
        assert (v['stratified_oracle']<=v['stratified']+2.e-6).all()
    if press:
        assert v['clipped'].max()<=1.
        assert (v['relative']<=v['unbounded']+2.e-6).all()
    else:assert np.isin(v['degenerate'],[0.,1.]).all()

def check_partition(home):
    subjects={}
    splits={}
    for t in TASKS:
        cfg=read(home/'cache'/t/'split.json')
        splits[t]=cfg['test']
        prior=set(cfg['train']['indices'])|set(cfg['val']['indices'])
        q=cfg['test']['indices']
        assert len(q)==len(set(q)) and not set(q)&prior
        if t[0]=='r':
            g=np.asarray(cfg['test']['group'],dtype=int)
            assert set(g)==set(range(9,14)) and len(g)==14010
            assert np.all(np.bincount(g)[9:]==2802)
            assert not set(g)&(set(cfg['train']['group'])|set(cfg['val']['group']))
            subjects[t]=(cfg['subjects'],g)
    assert splits['sv']['indices']==splits['sm']['indices']==list(range(15000,20000))
    assert subjects['rs'][0] and subjects['rs'][0]==subjects['rm'][0]
    return {t:r[1]for t,r in subjects.items()}

def label(r):
    if r['clock']=='legacy':return r['method']+'_'+r['recipe']
    return r['method']

def pressure_tensor(data,metric='relative',n=5000):
    # clock × method × training replication × array × condition × object
    a=np.empty((2,len(BASES),3,2,len(CONDITIONS),n),dtype=np.float64)
    for ic,clock in enumerate(CLOCKS):
        for im,method in enumerate(BASES):
            for ir,seed in enumerate(SEEDS):
                for ia,task in enumerate(ARRAYS):
                    for ik,kind in enumerate(CONDITIONS):
                        key=(clock,method,seed,task,kind)
                        v=data[key][metric]
                        assert v.shape==(n,)
                        a[ic,im,ir,ia,ik]=v
    assert np.isfinite(a).all()
    return a

def comparisons(a,draws=DRAWS):
    assert a.shape[:-1]==(2,len(BASES),3,2,len(CONDITIONS))
    assert CONDITIONS[:len(REGIMES)]==REGIMES
    primary=a[:,:,:,:,:len(REGIMES),:]
    x=primary.mean((2,3,4))
    assert x.shape==(2,len(BASES),a.shape[-1])and np.min(x.mean(2))>0.
    spec=[(i,BASES.index(m),j)for i in range(2)for m in CANDIDATES
          for j in range(len(BASES)) if j!=BASES.index(m)]
    assert len(spec)==FAMILY
    diff=np.stack([x[i,j]-x[i,b]for i,j,b in spec],axis=1)
    boot=paired_bootstrap(diff,draws)
    bounds=intervals(boot,len(spec))
    rows=[]
    for k,(i,j,b)in enumerate(spec):
        m=primary[i,j]
        control=primary[i,b]
        q=m-control
        sign=q.mean((2,3))
        seeds=q.mean((1,2,3))
        arrays=q.mean((0,2,3))
        kinds=q.mean((0,1,3))
        cells=q.mean((0,3))
        assert sign.shape==(3,2)and cells.shape==(2,7)
        assert abs(q.mean()-diff[:,k].mean())<1e-12
        row=dict(clock=CLOCKS[i],method=BASES[j],baseline=BASES[b],n=len(diff),
                 error=float(m.mean()),opponent=float(control.mean()),delta=float(q.mean()),
                 reduction_pct=diffpct(m.mean(),control.mean()),
                 family_lower=float(bounds[0,k]),lower=float(bounds[1,k]),
                 upper=float(bounds[2,k]),family_upper=float(bounds[3,k]),
                 draws=draws,family=FAMILY,benefit=int(bounds[3,k]<0),
                 objects_better=int((diff[:,k]<0).sum()),objects_tied=int((diff[:,k]==0).sum()),
                 wins_seed=int((seeds<0).sum()),wins_array=int((arrays<0).sum()),
                 wins_array_seed=int((sign<0).sum()),wins_condition=int((kinds<0).sum()),
                 wins_cells=int((cells<0).sum()),stable=int((sign<0).all()and bounds[3,k]<0))
        for k0,seed in enumerate(SEEDS):row['delta_'+str(seed)]=float(seeds[k0])
        for k0,task in enumerate(ARRAYS):row['delta_'+task]=float(arrays[k0])
        rows.append(row)
    return rows

def sensitivity(a):
    assert a.shape[4]==len(CONDITIONS)
    subsets={'primary':REGIMES,'extras_only':EXTRA,'no_smooth5':tuple(k for k in REGIMES if k!='smooth5'),
             'no_smooth':tuple(k for k in REGIMES if not k.startswith('smooth')),
             'impaired':REGIMES[1:]}
    subsets.update({k:(k,) for k in CONDITIONS})
    out=[]
    for i,clock in enumerate(CLOCKS):
        for name,subset in subsets.items():
            which=[CONDITIONS.index(s)for s in subset]
            for ia,task in ((None,'both'),(0,'sv'),(1,'sm')):
                z=np.take(a[i],which,axis=3)
                v=z if ia is None else z[:,:,ia:ia+1]
                m=v.mean(axis=(1,2,3,4))
                order=np.argsort(m,kind='stable')
                for j in order:
                    per_seed=v[j].mean(axis=(1,2,3))
                    out.append(dict(clock=clock,task=task,subset=name,method=BASES[j],
                          rank=int((m<m[j]).sum()+1),relative=float(m[j]),
                          seed_min=float(per_seed.min()),seed_max=float(per_seed.max()),
                          across_seed_sd=float(per_seed.std(ddof=1)),best=BASES[order[0]],
                          difference_from_best=float(m[j]-m[order[0]])))
    return out

def average_metrics(data):
    rows=[]
    for clock in CLOCKS:
        for method in BASES:
            for task in (*ARRAYS,'both'):
                now=[v for (c,m,s,t,k),v in data.items()if c==clock and m==method and
                     task in (t,'both')and k in REGIMES]
                assert len(now)==21*(2 if task=='both'else 1)
                row=dict(clock=clock,task=task,method=method)
                for metric in (*PERF,*RISK):
                    row[metric]=float(np.mean([u[metric].mean()for u in now]))
                for s in ('50','80','AURC'):
                    for k in ('energy','detail','change'):
                        row['gain_vs_'+k+s]=diffpct(row['risk'+s],row[k+s])
                row['gain_stratified']=diffpct(row['stratified'],row['stratified_energy'])
                rows.append(row)
    return rows

def bp_summary(data,subjects,draws=20000):
    # Within each task, keep methods with incomparable budgets separate.
    # Slice pairings across real geometries are never assumed.
    rows=[]
    stats={}
    for t in TASKS:
        names=sorted({(clock,method)for clock,method,seed,task in data if task==t})
        assert len(names)==15
        for clock,method in names:
            lines=[v for (c,m,s,a),v in data.items()if c==clock and m==method and a==t]
            assert len(lines)==(3 if clock in CLOCKS else 1)
            q=dict(task=t,clock=clock,method=method,replicates=len(lines),
                   units=5 if t.startswith('r')else 5000,
                   images_per_seed=14010 if t.startswith('r')else 5000)
            for metric in (*BPKEYS,*RISK):
                if metric not in lines[0]:
                    q[metric]=''
                    continue
                y=np.stack([v[metric]for v in lines])
                slice_mean=finite_mean(y)
                if t in subjects:
                    by_person=np.array([finite_mean(y[:,subjects[t]==j])for j in range(9,14)])
                    if by_person.dtype.kind in 'fiu':
                        q[metric]=float(by_person.mean())
                        if metric=='rmse':assert abs(q[metric]-slice_mean)<1.e-10
                    else:q[metric]=''
                else:q[metric]=slice_mean
                if metric=='rmse':
                    q['slice_rmse']=slice_mean
                    stats[clock,method,t]=np.stack([y[:,subjects[t]==j].mean(1)for j in range(9,14)],1)if t in subjects else y
                    q['seed_min']=float(y.mean(1).min())
                    q['seed_max']=float(y.mean(1).max())
            rows.append(q)
    diffs=[]
    for t in TASKS:
        for clock in CLOCKS:
            a=stats[clock,'global',t]
            for b in BP:
                if b=='global':continue
                x=stats[clock,b,t]
                assert x.shape==a.shape==(3,5 if t in subjects else 5000)
                z=a-x
                paired=z.mean(0)
                rec=dict(task=t,clock=clock,method='global',baseline=b,
                    reference_units=len(paired),delta_rmse=float(z.mean()),
                    reduction_pct=diffpct(a.mean(),x.mean()),units_won=int((paired<0).sum()),
                    seeds_won=int((z.mean(1)<0).sum()),min_delta=float(paired.min()),
                    max_delta=float(paired.max()),median_delta=float(np.median(paired)),
                    lower='',upper='',leave_one_min='',leave_one_max='')
                if t in subjects:
                    lo=(paired.sum()-paired)/(len(paired)-1)
                    rec.update(leave_one_min=float(lo.min()),leave_one_max=float(lo.max()))
                else:
                    ci=intervals(paired_bootstrap(paired[:,None],draws=draws,seed=251565),1)
                    rec.update(lower=float(ci[1,0]),upper=float(ci[2,0]))
                diffs.append(rec)
    return rows,diffs

def public_rows(data,fields):
    out=[]
    for key in sorted(data):
        v=data[key]
        clock,method,seed,task,*kind=key
        row=dict(task=task,clock=clock,method=method,seed=seed,
                 kind=kind[0]if kind else 'bp',records=len(v['rmse']))
        for k in (*fields,*RISK):row[k]=finite_mean(v[k])if k in v else ''
        out.append(row)
    return out

def evaluate(out,root,plan):
    dest=out/'tables'
    dest.mkdir(exist_ok=True)
    grouped=check_partition(root.parent)
    bp={}
    pressure={}
    for r,kind,v in records(out,root,plan):
        prefix=(r['clock'],label(r),r['seed'],r['task'])
        d=bp if kind=='bp'else pressure
        k=prefix if kind=='bp'else prefix+(kind,)
        assert k not in d
        d[k]=v
    assert len(bp)==124 and len(pressure)==864
    tensor=pressure_tensor(pressure)
    print('verified all metrics and object groups',flush=True)
    q=comparisons(tensor)
    img,pairs=bp_summary(bp,grouped)
    reports=dict(pressure_cells=public_rows(pressure,PERF),
        pressure_primary=average_metrics(pressure),pressure_differences=q,
        pressure_sensitivity=sensitivity(tensor),bp_cells=public_rows(bp,BPKEYS),
        bp_primary=img,bp_differences=pairs)
    for r in q:
        if r['baseline']in ('original','pooled','lag','separate','combined'):
            print('contrast',r['clock'],r['method'],r['baseline'],round(r['reduction_pct'],3),
                  round(r['family_upper'],7),r['wins_array_seed'],r['wins_cells'],flush=True)
    for r in img:
        if r['clock']in CLOCKS:print('bp',r['task'],r['clock'],r['method'],round(r['rmse'],7),flush=True)
    for name,table in reports.items():publish(dest/(name+'.csv'),table)
    put(dest/'statistics.json',dict(authorization=read(root/'released.json'),draws=DRAWS,
         bootstrap_seed=BOOTSEED,family=FAMILY,files={k:sha(dest/(k+'.csv'))for k in reports}))

if __name__=='__main__':
    assert __debug__
    evaluate(*map(Path,sys.argv[1:4]))
