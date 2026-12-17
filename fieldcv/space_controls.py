"""Paired mechanism checks with the old wide driver bank on identical masks."""
from .study import error,np,json,Path,argparse,hashlib,time
from .space_run import mask_sites,load_space
from .continuation import fit_reference,matrices,local_ridge,augmented,optimize,crossfit_extension
from . import split


def controls(s,z,sites):
    start=time.perf_counter()
    state=fit_reference(s,z,sites)
    P,V,_=matrices(s,state,state['q'],True)
    Q,U,_=matrices(s,state,z['q'],False)
    extra=local_ridge(s,z,state,sites)
    common=time.perf_counter()-start
    target,w=state['truth'],state['w']
    for arm in ('object320','geometry320','replicate'):
        t=time.perf_counter()
        if arm=='replicate':
            out=crossfit_extension(P,Q,V,U,extra,target,w,'adaptive')
        else:
            A=augmented(P,V,'joint')
            B=augmented(Q,U,'joint')
            if extra is not None:
                A=np.concatenate((A,extra[0]))
                B=np.concatenate((B,extra[1]))
            if arm=='object320':
                # Four Gram builds, four predictions and 320 steps, all
                # on a single simplex, with no access to the geometry gate.
                wt=w
                for i in range(4):
                    c=optimize(A[:,None],V,target,wt,'stack',80)
                    if i<3:
                        err=target-np.einsum('knpc,kc->npc',A,c)
                        mse=(w*(err**2).mean(2)).sum(1,keepdims=True)
                        wt=w/np.sqrt(mse+.05*mse.mean()+1.e-12)
                out=np.einsum('knpc,kc->npc',B,c)
            else:
                lo,hi=np.quantile(V.mean(0),[.2,.8])
                def gate(x):
                    if hi-lo<1.e-9:return np.full_like(x[0],.5)
                    return ((x.mean(0)-lo)/(hi-lo)).clip(0.,1.)
                a,b=gate(V),gate(U)
                out=np.zeros_like(B[0])
                for r,h in ((1-a,1-b),(a,b)):
                    c=optimize(A[:,None],V,target,w*(.2+r),'stack',160)
                    out+=h[...,None]*np.einsum('knpc,kc->npc',B,c)
        pred=out*state['sd']+state['mu']
        yield arm,pred,common+(time.perf_counter()-t)
    for name,pred,info in split.evaluate(s,z,sites,['stack320','split'],state['aligned']):
        yield 'prior_'+name,pred,info['seconds']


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
                for k in ('space_controls','split','space_run','continuation','observability',
                          'spatial_data','data','kernel','patches','study','external')}
    plan=dict(code=pins(),primary='replicate',
              arms=['object320','geometry320','replicate','prior_stack320','prior_split'],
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
                            scores={}
                            for name,est,elapsed in controls(s,z,sites):
                                avg,grp=error(est,y,z['w'],sd,g)
                                row=dict(task=task,seed=seed,layout=layout,n=n,sites=sites,arm=name,
                                         rmse=avg,groups=grp,metadata=meta,within_cap=elapsed<=a.cap,
                                         seconds=elapsed)
                                f.write(json.dumps(row,allow_nan=False)+'\n')
                                scores[name]=f"{avg:.5g}/{elapsed:.3f}"
                            f.flush()
                            if list(scores)!=plan['arms']:raise ValueError('missing arm')
                            print(task,layout,seed,n,sites,*scores.values(),flush=True)
    if plan['code']!=pins():raise ValueError('study changed')
    (a.out/'complete').write_text('ok')


if __name__=='__main__':
    main()
