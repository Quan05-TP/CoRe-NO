"""Supplementary diagnostics. No tunable decisions and no training.

Measure whether a risk ranking predicts signed, localized gradient
agreement for the SAME cell of the SAME object under two corruptions.
Uses only pre-committed predictions through the post-release reader.
"""
from pathlib import Path
from itertools import combinations
import math,sys,time,os
import numpy as np
import torch
from torch.nn import functional as F
from stage import put,sha
from schedule554 import CLOCKS,SEEDS,read
from profiles512 import REGIMES
from metrics526 import energy
from assessment514 import blocks
from statistics565 import BASES,ARRAYS,expected_rows,paired_bootstrap,intervals
from score533 import fetch,verify_files
from targets532 import authorize
from manifest559 import key,DESIGN,REVISION
from effects import publish
from banks513 import setting

SUBSETS=('intersection','matched')
RULES=('risk','cue','detail','change','shifted')
FIELDS=('offered','available','alignment','headroom',*RULES)
PAIRS=tuple(combinations(range(len(REGIMES)),2))
assert len(PAIRS)==21
def ranks(a):
    # Twice the cell mid-rank. Exact ties matter for flat-background controls.
    assert a.ndim==2 and a.shape[-1]==1024
    x=a.contiguous()
    ordered=x.sort(1).values
    return (torch.searchsorted(ordered,x)+torch.searchsorted(ordered,x,right=True)).to(torch.int16)

def support(cue):
    e=energy(cue)
    keep=e.argsort(dim=1,descending=True,stable=True)[:,:205]
    return e,torch.zeros_like(e,dtype=torch.bool).scatter_(1,keep,True)

def grad(x):
    i=x[:,:-1,:-1]
    return x[:,1:,:-1]-i,x[:,:-1,1:]-i

def sums(z):
    return blocks(F.pad(z,(0,1,0,1)))

def agreement(x,y):
    # The same interior forward differences and cell boundaries as score533.
    u,v=grad(x)
    a,b=grad(y)
    num=2.*sums(u*a+v*b)
    p=sums(u.square()+v.square())
    t=sums(a.square()+b.square())
    den=p+t
    s=torch.where(den>0.,num/den.clamp_min(torch.finfo(den.dtype).tiny),torch.zeros_like(den))
    return s.clamp(-1.,1.),p*.5

def observables(x,cue,risk):
    a,keep=support(cue)
    b=energy(x)
    d=energy(x-cue)
    r=ranks(risk)
    # Shift only the risk map, identically across the paired conditions.
    perm=r.view(len(x),32,32).roll((11,17),(1,2)).flatten(1)
    return keep,torch.stack((a,b,d),1),torch.stack((r,ranks(a),ranks(b),ranks(d),perm),1)

def compare(a,b):
    # Each record is (observable support, three powers, five ranks, score).
    ha,xa,ra,sa=a
    hb,xb,rb,sb=b
    take=ha & hb
    # Ratios of local RMS at most 5/4. Pooled offsets are the exact ones
    # in metrics526.energy and cancel on identical inputs.
    valid=(torch.minimum(xa,xb)>=.64*torch.maximum(xa,xb)).all(1)
    rank_win=(rb-ra).sign().float()
    diff=sa-sb
    out=[]
    for keep in (take,take&valid):
        n=keep.sum(1)
        denom=n.clamp_min(1)
        avg=((sa+sb)*.5*keep).sum(1)/denom
        bound=(diff.abs()*.5*keep).sum(1)/denom
        gain=(rank_win*(diff*.5*keep)[:,None]).sum(2)/denom[:,None]
        v=torch.stack((n,n>0,avg,bound,*gain.unbind(1)),1)
        out.append(v)
    return torch.stack(out,1)

def check_tensor(z):
    assert z.shape[-2:]==(2,len(FIELDS))
    assert torch.isfinite(z).all()
    assert ((z[...,0]>=0)&(z[...,0]<=205)).all()
    assert torch.equal(z[...,1],(z[...,0]>0).to(z.dtype))
    assert (z[...,2].abs()<=1.00001).all()
    assert ((z[...,3]>=0)&(z[...,3]<=1.00001)).all()
    assert (z[...,4:].abs()<=z[...,3:4]+1.e-6).all()
    assert (z[...,1,0]<=z[...,0,0]).all()

def fixture():
    torch.manual_seed(573)
    t=torch.zeros(3,256,256)
    t[:,:128]=1.
    u=t.roll(2,1)
    v,w=agreement(t,t)
    assert v[w>0].min()>.99999 and not v[w==0].any()
    assert not agreement(t*0,t)[0].any() and not agreement(t,u)[0].any()
    assert (agreement(-t,t)[0][w>0]<-.99999).all()
    assert torch.allclose(agreement(2*t,t)[0][w>0],torch.full_like(v[w>0],.8))
    q=torch.rand(3,1024)
    q[:,3:9]=.55
    assert torch.equal(ranks(q),ranks(1.+q.double()*5))
    assert torch.equal(ranks(q)[:,3],ranks(q)[:,8])
    c=torch.rand_like(t)
    a=(*observables(t,c,q),v)
    b=(*observables(t,c,q+1.),v*(-1.))
    # A strictly increasing re-mapping cannot yield a within-record benefit.
    b=(b[0],b[1],a[2],b[3])
    m=compare(a,b)
    check_tensor(m)
    assert not m[...,4:].any()
    take=torch.zeros_like(q,dtype=torch.bool)
    take[:,0]=True
    p=torch.ones(3,3,1024)
    r=torch.ones(3,len(RULES),1024,dtype=torch.int16)
    hi=(take,p,r,torch.ones_like(q))
    lo=(take,p,r*2,-torch.ones_like(q))
    out=compare(hi,lo)
    check_tensor(out)
    assert (out[...,4:]==1.).all()and torch.equal(out,compare(lo,hi))
    out=compare(hi,(take,p*.63,r*2,lo[-1]))
    check_tensor(out)
    assert out[:,0,0].min()==1 and not out[:,1].any()
    m=compare(hi,(~take,p,r,torch.zeros_like(q)))
    assert not m.any()
    # The signal cannot enter the decision rule through the target.
    e=observables(c,t,q)
    assert all(torch.equal(x,y) for x,y in zip(e,observables(c,t,q)))
    print('orientation, localization, amplitude, rank invariance, ties, support, symmetry and bounds passed',flush=True)

def assigned(slot):
    assert 0<=slot<8
    return ARRAYS[slot//4],BASES[slot%4::4]

def records(root,plan):
    info,rows=authorize(root,plan)
    v=read(plan)
    assert v['design']==DESIGN and v['protocol_commit']==REVISION
    verified=read(root/'references'/'verified.json')
    assert info==verified['authorization']
    expected=expected_rows(root.parent)
    items={}
    for row in rows:
        if row['track']!='pressure':continue
        item=expected[key(row)]
        k=tuple(item[p] for p in ('task','method','clock','seed'))
        assert k not in items and item['task']==row['task']
        items[k]=row
    assert len(items)==96
    return info,items,verified

def token(task,method,clock,seed):return f'{task}_{method}_{clock}_{seed}'

@torch.no_grad()
def run(out,slot,root,plan):
    assert __debug__ and out.parent==root.parent and out.name=='alignment573'
    setting()
    assert torch.cuda.device_count()==1
    start=time.monotonic()
    out.mkdir(exist_ok=True)
    info,items,verified=records(root,plan)
    task,group=assigned(slot)
    cues={}
    for k in REGIMES:
        x,c=fetch(root,task,k,verified)
        if not cues:ref=x
        else:assert torch.equal(ref,x)
        cues[k]=c
        del x
    n=len(ref)
    assert n==5000 and len(group)==2
    hashes={}
    for method in group:
        for clock in CLOCKS:
            for seed in SEEDS:
                row=items[task,method,clock,seed]
                name=token(task,method,clock,seed)
                p=out/(name+'.npy')
                meta=p.with_suffix('.json')
                if not meta.exists():
                    packs=[]
                    for k in REGIMES:
                        pred,risk=verify_files(root,row,k)
                        data=[]
                        for j in range(0,n,128):
                            f=slice(j,j+128)
                            x=pred[f].cuda().clamp(0.,1.)
                            r=risk[f].cuda()
                            a=observables(x,cues[k][f],r)
                            s,_=agreement(x,ref[f])
                            data.append((*a,s))
                        packs.append(tuple(torch.cat(parts) for parts in zip(*data)))
                        del pred,risk,data
                    z=torch.stack([compare(packs[i],packs[j]) for i,j in PAIRS])
                    assert z.shape==(21,n,2,len(FIELDS))
                    check_tensor(z)
                    with p.with_suffix('.partial').open('wb')as fd:np.save(fd,z.cpu().numpy())
                    os.replace(p.with_suffix('.partial'),p)
                    put(meta,dict(entry=row,authorization=info,sha256=sha(p)))
                    del packs,z
                cfg=read(meta)
                assert cfg==dict(entry=row,authorization=info,sha256=sha(p))
                hashes[name]=sha(meta)
                print('complete',slot,name,round(time.monotonic()-start,1),flush=True)
    assert len(hashes)==12
    put(out/f'slot{slot}.json',hashes)

def reduce(out,root,plan,draws=20000):
    info,items,verified=records(root,plan)
    table=[]
    cells=[]
    focus={}
    visits=set()
    for slot in range(8):
        receipts=read(out/f'slot{slot}.json')
        task,group=assigned(slot)
        for method in group:
            for clock in CLOCKS:
                seeds=[]
                for seed in SEEDS:
                    name=token(task,method,clock,seed)
                    assert name not in visits
                    visits.add(name)
                    m=out/(name+'.json')
                    assert sha(m)==receipts[name]
                    p=m.with_suffix('.npy')
                    assert read(m)==dict(entry=items[task,method,clock,seed],authorization=info,sha256=sha(p))
                    v=np.load(p,allow_pickle=False).astype(np.float64)
                    assert v.shape==(21,5000,2,len(FIELDS))and np.isfinite(v).all()
                    seeds.append(v)
                a=np.stack(seeds)
                # Missing eligible cells for a pair are a tie with zero gain.
                # Do not weight objects by the number of available cells.
                for b,subset in enumerate(SUBSETS):
                    d=a[:,:,:,b,:]
                    for j,(k,l)in enumerate(PAIRS):
                        cells.append(dict(task=task,method=method,clock=clock,subset=subset,
                            first=REGIMES[k],second=REGIMES[l],**dict(zip(FIELDS,d[:,j].mean((0,1))))))
                    seed_means=d[...,4].mean((1,2))
                    table.append(dict(task=task,method=method,clock=clock,subset=subset,
                        seed_min=float(seed_means.min()),seed_max=float(seed_means.max()),
                        **dict(zip(FIELDS,d.mean((0,1,2))))))
                    if method=='separate'and subset=='matched':
                        focus[task,clock]=d.mean((0,1))
    assert len(visits)==96 and len(table)==64 and len(cells)==1344
    a=np.stack(list(focus.values())).mean(0)
    assert a.shape==(5000,len(FIELDS))
    delta=a[:,4]
    spec={'vs_random':delta}
    for j,k in enumerate(RULES[1:]):
        spec['vs_'+k]=delta-a[:,5+j]
        if k!='shifted':spec['vs_reverse_'+k]=delta+a[:,5+j]
    assert len(spec)==8
    z=np.stack(list(spec.values()),1)
    b=intervals(paired_bootstrap(z,draws,seed=88573),len(spec))
    comps=[]
    for k,name in enumerate(spec):
        comps.append(dict(comparison=name,n=len(z),draws=draws,mean=float(z[:,k].mean()),family_lo=float(b[0,k]),
                          lower=float(b[1,k]),upper=float(b[2,k]),family_hi=float(b[3,k]),
                          positive=int((z[:,k]>0).sum()),ties=int((z[:,k]==0).sum())))
    for k,rows in (('alignment',table),('alignment_pairs',cells),('alignment_contrasts',comps)):
        publish(out/(k+'.csv'),rows)
    put(out/'analysis.json',dict(authorization=info,files={k:sha(out/(k+'.csv'))for k in
                        ('alignment','alignment_pairs','alignment_contrasts')}))
    print('paired structure gain',comps[0],flush=True)

if __name__=='__main__':
    assert __debug__
    if sys.argv[1]=='fixture':
        torch.set_num_threads(2)
        fixture()
    else:
        out,root,plan=map(Path,(sys.argv[1],sys.argv[3],sys.argv[4]))
        if sys.argv[2]=='reduce':reduce(out,root,plan)
        else:run(out,int(sys.argv[2]),root,plan)
