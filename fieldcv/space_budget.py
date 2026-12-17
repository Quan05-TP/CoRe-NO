"""Fresh reference draws for a lower-cost geometry-only spatial selector."""
from .study import error,np,json,Path,argparse,hashlib,time
from .space_run import load_space,mask_sites
from .continuation import fit_reference,matrices,augmented,optimize,local_ridge


def predict(A,B,V,U,y,w,mode):
    if mode=='regime':
        lo,hi=np.quantile(V.mean(0),[.2,.8])
        def gate(t):
            if hi-lo<1.e-9:return np.full_like(t[0],.5)
            return ((t.mean(0)-lo)/(hi-lo)).clip(0.,1.)
        a,b=gate(V),gate(U)
        out=np.zeros_like(B[0])
        for weight,r in ((1-a,1-b),(a,b)):
            c=optimize(A[:,None],V,y,w*(.2+weight),'stack',32)
            out+=r[...,None]*np.einsum('knpc,kc->npc',B,c)
        return out
    steps={'external320':320,'long':1280,'global':0,'object320':80}[mode]
    loss=w
    for i in range(4 if mode=='object320' else 1):
        c=optimize(A[:,None],V,y,loss,'global' if mode=='global' else 'stack',steps)
        if mode=='object320' and i<3:
            err=y-np.einsum('knpc,kc->npc',A,c)
            mse=(w*(err**2).mean(2)).sum(1,keepdims=True)
            loss=w/np.sqrt(mse+.05*mse.mean()+1.e-12)
    return np.einsum('knpc,kc->npc',B,c)


def main():
    p=argparse.ArgumentParser()
    for k in ('root','po-root','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--tasks',nargs='+',default=['HX','LDC'])
    p.add_argument('--seeds',nargs='+',type=int,default=[1009,1013,1019,1021,1031,1033,1039,1049,1051,1061])
    p.add_argument('--repeats',type=int,default=3)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    def pins():
        return {k:hashlib.sha256(Path(__file__).with_name(k+'.py').read_bytes()).hexdigest()
                for k in ('space_budget','space_run','continuation','observability',
                          'spatial_data','data','kernel','patches','study','external')}
    arms=['global','external320','object320','long','regime']
    plan=dict(code=pins(),primary='regime',arms=arms,tasks=a.tasks,layouts=['scatter','block'],
              counts=[16,48],seeds=a.seeds,repeats=a.repeats,cap=60.)
    (a.out/'plan.json').write_text(json.dumps(plan,indent=2))
    with (a.out/'rows.jsonl').open('x') as f:
        for t in a.tasks:
            for seed in a.seeds:
                rng=np.random.default_rng(seed)
                for layout in plan['layouts']:
                    for n in plan['counts']:
                        s,z,y,sd,g,meta=load_space(t,a.root,a.po_root,seed,n,layout)
                        mask_sites(s,z,0)
                        start=time.perf_counter()
                        st=fit_reference(s,z,0)
                        P,V,_=matrices(s,st,st['q'],True)
                        Q,U,_=matrices(s,st,z['q'],False)
                        A=augmented(P,V,'joint')
                        B=augmented(Q,U,'joint')
                        extra=local_ridge(s,z,st,0)
                        if extra is not None:
                            A=np.concatenate((A,extra[0]))
                            B=np.concatenate((B,extra[1]))
                        common=time.perf_counter()-start
                        times={k:[] for k in arms}
                        preds={}
                        for repeat in range(a.repeats):
                            for arm in rng.permutation(arms):
                                start=time.perf_counter()
                                out=predict(A,B,V,U,st['truth'],st['w'],arm)
                                pred=out*st['sd']+st['mu']
                                times[arm].append(time.perf_counter()-start)
                                preds[arm]=pred
                        for arm in arms:
                            avg,grp=error(preds[arm],y,z['w'],sd,g)
                            elapsed=common+float(np.median(times[arm]))
                            row=dict(task=t,seed=seed,layout=layout,n=n,sites=0,arm=arm,
                                     rmse=avg,groups=grp,metadata=meta,within_cap=elapsed<=plan['cap'],
                                     seconds=elapsed,common=common,exclusive=times[arm])
                            f.write(json.dumps(row,allow_nan=False)+'\n')
                        f.flush()
                        print(t,seed,layout,n,flush=True)
    if pins()!=plan['code']:raise ValueError('study changed')
    (a.out/'complete').write_text('ok')


if __name__=='__main__':
    main()
