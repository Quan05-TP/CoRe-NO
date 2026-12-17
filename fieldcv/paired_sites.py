"""Change site overlap at constant reference and evaluation budgets."""
from .compare import load,unseen,error,hashlib,json,np,Path,argparse
from .split import evaluate


def paired(s,z,y,g,seed):
    def fresh(d):
        return {k:v.copy() for k,v in d.items()}
    cut,zo,_,_=unseen(fresh(s),fresh(z),y,g,seed)
    loc=s['q'][0]
    pool=np.flatnonzero((loc[:,None]==cut['q'][0]).all(-1).any(1))
    n=len(loc)-len(pool)
    drop=np.random.default_rng(seed+999).choice(pool,n,replace=False)
    keep=np.ones(len(loc),bool)
    keep[drop]=False
    other=fresh(s)
    for k in ('q','w','y'):other[k]=other[k][:,keep]
    other['w']/=other['w'].sum(1,keepdims=True)
    Q=zo['q'][zo['w']>0]
    for d,match in [(cut,False),(other,True)]:
        if not np.all((Q[:,None]==d['q'][0]).all(-1).any(1)==match):
            raise ValueError('overlap failed')
    return cut,other,zo


def main():
    p=argparse.ArgumentParser()
    for k in ('root','out','po-root'):
        p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    seeds=[401,419,443,467,491,509,541,557,577,601]
    arms=['global','per_channel','stack','stack320','split']
    code={k.name:hashlib.sha256(k.read_bytes()).hexdigest() for k in Path(__file__).parent.glob('*.py')}
    (a.out/'plan.json').write_text(json.dumps(dict(seeds=seeds,arms=arms,code=code,n=48,cap=12),indent=2))
    with (a.out/'rows.jsonl').open('x') as out:
        for task in ['HX','LDC']:
            for seed in seeds:
                s,z,y,sd,g=load(task,a.root,a.po_root,seed,48)
                cut,other,q=paired(s,z,y,g,seed+271828)
                for overlap,ref in [(False,cut),(True,other)]:
                    for arm,est,meta in evaluate(ref,q,0,arms,True):
                        avg,groups=error(est,y,q['w'],sd,g)
                        row=dict(task=task,seed=seed,overlap=overlap,arm=arm,rmse=avg,groups=groups,
                                 count=ref['q'].shape[1],within_cap=meta['seconds']<=12,**meta)
                        out.write(json.dumps(row,allow_nan=False)+'\n')
                        if arm=='split':print(task,seed,overlap,avg,flush=True)
    (a.out/'complete').write_text('ok')


if __name__=='__main__':
    main()
