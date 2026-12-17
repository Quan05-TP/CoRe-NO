"""Share identical candidate computation and charge its full cost to each arm."""
from .study import error,load,np,time,json,Path,argparse,hashlib
from .patches import build,design,regions,fit_mixture,combine


def run(s,z,sites,arms,omit_site=False):
    start=time.perf_counter()
    y,mu,sd,pr,err,w,phi=build(s,z,sites,omit_site)
    common=time.perf_counter()-start
    models={}
    for a in arms:
        t=time.perf_counter()
        mix=fit_mixture(err,w,phi,a)
        if (mix.min()<-1.e-8 or not np.allclose(mix.sum(0),1.)):
            raise ArithmeticError('bad mixture')
        models[a]=[mix,[],time.perf_counter()-t]
    for i in range(0,len(z['q']),64):
        t=time.perf_counter()
        q=z['q'][i:i+64]
        forecast=design(s,q,y,pr[:,i:i+len(q)])
        basis=regions(q)
        common+=time.perf_counter()-t
        for a in arms:
            mix,parts,_=models[a]
            t=time.perf_counter()
            parts.append(combine(forecast,mix,basis)*sd+mu)
            models[a][2]+=time.perf_counter()-t
    for a,(mix,parts,extra) in models.items():
        t=time.perf_counter()
        output=np.concatenate(parts)
        extra+=time.perf_counter()-t
        yield str(a),output,dict(common=common,extra=extra,seconds=common+extra,
            models=len(mix),active=int((mix.max((1,2))>1.e-8).sum()))


def unseen(s,z,y,g,seed=271828):
    """Reserve a quarter of aligned reference sites before fitting anything."""
    loc=s['q'][0]
    if not (s['q']==loc).all():raise ValueError('aligned sites required')
    # Deterministic stratification by quadrant, independent of field values.
    region=(loc[:,0]>.5).astype(int)+2*(loc[:,1]>.5)
    rng=np.random.default_rng(seed)
    hold=np.concatenate([rng.permutation(np.flatnonzero(region==r))[::4] for r in np.unique(region)])
    keep=np.ones(len(loc),bool)
    keep[hold]=False
    for name in ['q','w','y']:s[name]=s[name][:,keep].copy()
    s['w']/=s['w'].sum(1,keepdims=True)
    seen=np.any((z['q'][:,:,None]==loc[hold]).all(-1),2)
    z['w']*=seen
    good=z['w'].sum(1)>0
    if not good.all():raise ValueError('at least one unseen query required per object')
    z['w']/=z['w'].sum(1,keepdims=True)
    return s,z,y,g


def main():
    p=argparse.ArgumentParser()
    for k in ('root','po-root','out'):
        p.add_argument('--'+k,required=True,type=Path)
    p.add_argument('--tasks',nargs='+',default=['HX','LDC','Lake','AR','PO'])
    p.add_argument('--seeds',nargs='+',type=int,default=[29,47,71,101,137,157])
    p.add_argument('--counts',type=int,nargs='+',default=[16,48])
    p.add_argument('--cap',default=12.,type=float)
    p.add_argument('--unseen',action='store_true')
    p.add_argument('--omit-site',action='store_true')
    p.add_argument('--split',action='store_true')
    p.add_argument('--resample-sites',action='store_true')
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    def code():
        return {k:hashlib.sha256(Path(__file__).with_name(k).read_bytes()).hexdigest()
                for k in ['kernel.py','data.py','study.py','patches.py','compare.py','split.py']}
    arms=['global','channel','patch','contrast','local','stack','project']
    engine=run
    if a.split:
        from .split import evaluate as engine
        arms=['global','per_channel','stack','stack320','split']
    pinned=code()
    plan=dict(code=pinned,arms=arms,primary='split' if a.split else 'project',seeds=a.seeds,counts=a.counts,tasks=a.tasks,
              cap=a.cap,unseen=a.unseen,omit_site=a.omit_site,resample_sites=a.resample_sites)
    (a.out/'plan.json').write_text(json.dumps(plan,indent=2))
    with (a.out/'rows.jsonl').open('x') as f:
        for task in a.tasks:
            for seed in a.seeds:
                for n in a.counts:
                    for sites in ([0,16] if task=='AR' else [0]):
                        s,z,y,sd,g=load(task,a.root,a.po_root,seed,n)
                        if a.unseen:s,z,y,g=unseen(s,z,y,g,seed+271828 if a.resample_sites else 271828)
                        for d in (s,z):
                            if d['sy'].shape[1]:
                                allowed=np.zeros(d['sy'].shape[1],bool)
                                if sites:allowed[::len(allowed)//sites]=True
                                d['sy'][:,~allowed]=np.nan
                        order=np.random.default_rng([seed,n,sites]).permutation(arms)
                        r=[]
                        for name,est,meta in engine(s,z,sites,order,a.omit_site):
                            avg,bygroup=error(est,y,z['w'],sd,g)
                            entry=dict(task=task,n=n,sites=sites,seed=seed,arm=name,rmse=avg,
                                groups=bygroup,within_cap=meta['seconds']<=a.cap,**meta)
                            f.write(json.dumps(entry,allow_nan=False)+'\n')
                            r.append(entry)
                        f.flush()
                        print(task,seed,n,sites,*(f"{k['arm']}={k['rmse']:.5g}/{k['seconds']:.2f}" for k in r),flush=True)
    if code()!=pinned: raise RuntimeError('changed code')
    (a.out/'complete').write_text('ok')


if __name__=='__main__':
    main()
