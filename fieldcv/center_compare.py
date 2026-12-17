"""Join the two locked local extensions and the separate matched-reference GPU ledger."""
import argparse
import csv
from pathlib import Path
from . import center_extension as ex
from .center_extension import cc, np, require, SEEDS, run

EXT = 'b43e29d8cb122d65bbc62a836ccd55689a1ece25c5b0e763bc452d20a3f59c11'
SPECIAL = {'HX':'head','LDC':'quadratic'}
CONTROL = '9ffc5136377213f0355450b7392ef6bc8903bf4810add4c55454dcde749fd905'


def boot(values,n=10000):
    """Resample reference draws and target objects, paired across all arms."""
    m,s,g=values.shape
    rng=np.random.default_rng(607)
    draws=np.empty((n,m))
    for i in range(0,n,250):
        k=min(250,n-i)
        a=rng.multinomial(s,np.full(s,1./s),size=k)/s
        b=rng.multinomial(g,np.full(g,1./g),size=k)/g
        draws[i:i+k]=np.einsum('bs,msg,bg->bm',a,values,b,optimize=True)
    return draws


def checked(path,receipt,files):
    require(set(receipt)==set(files),'missing receipt')
    for name in files:
        require(run.digest(path/name)==receipt[name],'hash mismatch '+name)


def load(gpu):
    from . import center_control as control
    old,ext=cc.OUT,ex.OUT
    stress=control.OUT
    checked(old,cc.record(old/'complete.json'),
            ['plan.json','started.json','contrasts.csv','timing.csv','object_errors.npz'])
    done=cc.record(ext/'complete.json')
    check=cc.record(stress/'complete.json')
    checked(stress,check['sha256'],['plan.json','started.json','timing.csv','errors.npz'])
    require(check['groups']==done['groups'] and run.digest(stress/'plan.json')==CONTROL
            and cc.record(stress/'started.json')['atlas']==cc.record(ext/'started.json')['atlas'],
            'mismatched stress controls')
    checked(ext,done['sha256'],['plan.json','started.json','timing.csv','errors.npz'])
    require(run.digest(old/'plan.json')==ex.FIRST and run.digest(ext/'plan.json')==EXT,'plan')
    require(cc.record(old/'started.json')['atlas']==cc.record(ext/'started.json')['atlas'],'Atlas audit')
    meta=cc.record(gpu/'manifest.json')
    require(meta['formal']['audit_sha256']==cc.record(old/'started.json')['atlas']['audit_sha256'],
            'wrong formal audit')
    require(meta['plan_sha256']==ex.FIRST and
            meta['trainer_sha256']==cc.record(ext/'plan.json')['code']['recovery/center_gpu.py']
            and meta['score_sha256']=='912d9705c2763cb5f91ce5a5af04ef17d678517943f4b49474420f6f03b47db6'
            and meta['records_sha256']==ex.sha(ex.encode(meta['records'])),'GPU provenance')
    require(meta['groups_sha256']==done['groups'] and meta['models']==ex.NETS and
            meta['seeds']==list(SEEDS) and run.digest(gpu/'errors.npz')==meta['errors_sha256'],'GPU ordering')
    arrays={}
    for t in ex.MODELS:
        names=list(cc.ARMS[t])+list(ex.MODELS[t])+list(control.ARMS)+ex.NETS
        require(len(names)==len(set(names)),'duplicate arms')
        chunks=[]
        for path,arms in ((old/'object_errors.npz',cc.ARMS[t]),
                          (ext/'errors.npz',ex.MODELS[t]),(stress/'errors.npz',control.ARMS),
                          (gpu/'errors.npz',ex.NETS)):
            with np.load(path,allow_pickle=False) as a:
                x=a[t]
                require(x.shape==(len(arms),5,*{'HX':(310,5),'LDC':(988,4)}[t]) and
                        np.isfinite(x).all() and (x>=0).all(),'incomplete '+t+' error array')
                chunks.append(x)
        arrays[t]=(names,np.concatenate(chunks))
    timings={}
    for folder in (old,ext,stress):
        with (folder/'timing.csv').open(encoding='utf8') as f:
            for row in csv.DictReader(f):
                key=(row['task'],row['model'],int(row['seed']))
                require(key not in timings,'duplicate time')
                timings[key]=dict(fit_predict_cpu_s=float(row['cpu_seconds']),
                                  fit_predict_wall_s=float(row['seconds']))
    for t in ex.MODELS:
        for model in ex.NETS:
            m,b=model.split('.')
            for seed in SEEDS:
                key=f'{t}.{m}.{seed}.{b}'
                rec=meta['records'][key]
                require(rec['key']==key and (rec['steps']==2000 if b=='updates' else
                        90<=rec['seconds']<93),'budget')
                timings[t,model,seed]=dict(gpu_train_s=rec['seconds'],gpu_infer_s=rec['inference_seconds'],
                                           steps=rec['steps'],params=rec['params'])
    return arrays,timings


def contrast(t,names,errors,n=10000):
    values=errors[:,:,:,0]
    avg=values.mean((1,2))
    draws=boot(values,n)
    require(np.all(draws>0),'zero denominator')
    for name in ('shared',SPECIAL[t],ex.CONTROLS[t],'QPE.updates','QPE.clock'):
        i=names.index(name)
        lo,hi=np.percentile(1-draws[:,i:i+1]/draws,[2.5,97.5],axis=0)
        for j,other in enumerate(names):
            if j==i:
                continue
            diff=values[j]-values[i]
            wins=diff.mean(1)>0
            yield dict(system=t,model=name,control=other,rmse=avg[i],control_rmse=avg[j],
                       gain=1-avg[i]/avg[j],lo=lo[j],hi=hi[j],seed_wins=int(wins.sum()),
                       target_wins=int((diff.mean(0)>0).sum()),targets=diff.shape[1],
                       stable=bool((diff.sum()-diff.sum(1)>0).all()))


def panels(arrays,timings):
    rows=[]
    for t,(names,x) in arrays.items():
        for i,m in enumerate(names):
            r=x[i]
            info=[timings[t,m,s] for s in SEEDS]
            cost={k:np.mean([v[k] for v in info]) for k in info[0]}
            e=r[:,:,0]
            tail=np.partition(e,-int(np.ceil(.1*e.shape[1])),axis=1)[:,-int(np.ceil(.1*e.shape[1])):]
            row=dict(system=t,model=m,rmse=e.mean(),worst_decile=tail.mean(),
                     across_draw_sd=e.mean(1).std(ddof=1),**cost)
            row.update({f'channel{j}':v for j,v in enumerate(r.mean((0,1))[1:])})
            rows.append(row)
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gpu',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    a=p.parse_args()
    arrays,timings=load(a.gpu)
    rows=panels(arrays,timings)
    columns=list(dict.fromkeys(k for row in rows for k in row))
    rows=[{k:r.get(k,'') for k in columns} for r in rows]
    comparisons=[c for t,(names,x) in arrays.items() for c in contrast(t,names,x)]
    a.out.mkdir(exist_ok=False,parents=True)
    cc.table(a.out/'models.csv',rows)
    cc.table(a.out/'paired.csv',comparisons)
    cc.create(a.out/'complete.json',{f:run.digest(a.out/f) for f in ('models.csv','paired.csv')})
    print('systems',len(arrays),'arms',len(rows),'paired contrasts',len(comparisons))


if __name__=='__main__':
    main()
