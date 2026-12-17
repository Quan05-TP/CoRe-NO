"""Paired spatial extrapolation study. No test splits or cloud resources."""
from .study import error,np,json,Path,argparse,hashlib
from .spatial_data import load_space
from .continuation import evaluate
from .observability import ambiguity_pair,multiscale_power
from scipy.stats import spearmanr


def mask_sites(s,z,k):
    for d in (s,z):
        length=d['sy'].shape[1]
        if k and (length<k or length%k):raise ValueError('panel not available')
        valid=np.zeros(length,bool)
        if k:valid[::length//k]=True
        d['sy'][:,~valid]=np.nan


def geometry(s,z):
    # A witness concerns one reference layout, not a pooled field.
    r=s['q'][0,s['w'][0]>0]
    pts=z['q'][z['w']>0]
    p=multiscale_power(r,pts)
    # Use one short-scale witness across all systems. Long-scale power can
    # have unresolved null directions on densely sampled airfoil geometries.
    j=int(p[0].argmax())
    for length in (.05,.025,.0125):
        try:
            witness=ambiguity_pair(r,pts[j],np.vstack((r,pts[j])),length=length)
            break
        except ArithmeticError:
            if length==.0125:raise
    return dict(power_mean=p.mean(1).tolist(),rank=witness['numerical_rank'],
                half_gap=witness['half_gap'],mismatch=witness['max_sample_error'],
                sites=len(r),query=pts[j].tolist(),witness_length=length)


def diagnostic(pred,y,w,sd,U):
    # Diagnostic, never used to choose a method or fit a model.
    valid=w>0
    err=np.sqrt((((pred-y)/sd)**2).mean(2))[valid]
    risk=U.mean(0)[valid]
    idx=np.argsort(risk)
    n=max(1,len(err)//4)
    corr=spearmanr(risk,err).statistic if np.ptp(risk)>1.e-9 and np.ptp(err)>0 else np.nan
    return dict(rho=None if not np.isfinite(corr) else float(corr),
                low=float(err[idx[:n]].mean()),high=float(err[idx[-n:]].mean()))


def main():
    p=argparse.ArgumentParser()
    for k in ('root','po-root','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--tasks',nargs='+',default=['HX','LDC','Lake','PO','AR'])
    p.add_argument('--seeds',nargs='+',type=int,default=[811,823,857,863,877,907,919,929,941,953])
    p.add_argument('--counts',nargs='+',type=int,default=[16,48])
    p.add_argument('--layouts',nargs='+',default=['scatter','block'])
    p.add_argument('--cap',type=float,default=60.)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    def pins():
        return {k:hashlib.sha256(Path(__file__).with_name(k+'.py').read_bytes()).hexdigest()
                for k in ('space_run','continuation','observability','spatial_data','data','kernel','patches','study','external')}
    plan=dict(code=pins(),primary='adaptive',arms=['global','channel','stack','stack320','separate','resolved','pooled320','support','external320','contrast','adaptive'],
              tasks=a.tasks,layouts=a.layouts,counts=a.counts,seeds=a.seeds,cap=a.cap)
    (a.out/'plan.json').write_text(json.dumps(plan,indent=2))
    with (a.out/'rows.jsonl').open('x') as f:
        for task in a.tasks:
            for seed in a.seeds:
                for layout in a.layouts:
                    for n in a.counts:
                        for sites in ([0,16] if task=='AR' else [0]):
                            s,z,y,sd,g,meta=load_space(task,a.root,a.po_root,seed,n,layout)
                            mask_sites(s,z,sites)
                            meta['geometry_diagnostic']=geometry(s,z)
                            scores={}
                            for name,est,U,info in evaluate(s,z,sites):
                                avg,grp=error(est,y,z['w'],sd,g)
                                row=dict(task=task,seed=seed,layout=layout,n=n,sites=sites,arm=name,
                                         rmse=avg,groups=grp,metadata=meta,within_cap=info['seconds']<=a.cap,
                                         **info,**diagnostic(est,y,z['w'],sd,U))
                                f.write(json.dumps(row,allow_nan=False)+'\n')
                                scores[name]=f"{avg:.5g}/{info['seconds']:.3f}"
                            f.flush()
                            if list(scores)!=plan['arms']:raise ValueError('missing arm')
                            print(task,layout,seed,n,sites,*scores.values(),flush=True)
    if plan['code']!=pins():raise ValueError('study changed')
    (a.out/'complete').write_text('ok')


if __name__=='__main__':
    main()
