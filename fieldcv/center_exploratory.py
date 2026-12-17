"""One post hoc replay on previously scored center objects.

This separate study neither edits earlier ledgers nor selects a replacement
winner. All arms, equivalent implementations and contrasts are locked together.
"""
import argparse
import csv
from pathlib import Path
import tempfile
from time import perf_counter, process_time

from . import geometry_compare as gc, hx_transport as hx, cavity_equilibrium as ldc
from .geometry_compare import cc, ex, base, SEEDS, run, np, require

OUT = cc.OUT.parent/'center_exploratory'
BATCH = cc.BATCH
NO_FLOW = {'no_flow_raw':dict(transformed=False,share=False),
           'no_flow_selected':dict(transformed=False,share=False,select=True),
           'no_flow_lifted':dict(share=False)}
ARMS = {'HX':tuple(m for m in hx.ARMS if m not in ('geometry','dual_fixed','dual_selected','dual_linear')),
        'LDC':tuple(m for m in ldc.ARMS if m not in ('old_shared','old_ridge'))+tuple(NO_FLOW)}
FOCAL = {'HX':('transport',),'LDC':('equilibrium','no_flow')}
EQUAL = [('equilibrium','lifted_ridge'),('raw_pool','raw_ridge'),('no_flow','no_flow_lifted')]
SCOPE = 'Post hoc analysis on reused center test objects after formal scoring. No replacement or tuning.'


def gate_check(root,atlas,audit,gpu):
    cfg,train = ex.verify(root,base.EXT)
    gate = cc.receipt_gate(atlas,audit)
    require(gate==cc.record(cc.OUT/'started.json')['atlas'],'different formal audit')
    meta = cc.record(gpu/'manifest.json')
    require(meta['formal']['audit_sha256']==gate['audit_sha256'] and meta['plan_sha256']==ex.FIRST
            and meta['seeds']==list(SEEDS) and meta['models']==ex.NETS
            and meta['errors_sha256']==run.digest(gpu/'errors.npz')
            and meta['records_sha256']==cc.sha(cc.encode(meta['records'])),'GPU evidence')
    for mod,pin in ((gc.center_geometry,gc.GEOMETRY),(gc.center_dual,gc.DUAL)):
        done = cc.record(mod.OUT/'complete.json')
        base.checked(mod.OUT,done['sha256'],['plan.json','started.json','timing.csv','errors.npz'])
        require(run.digest(mod.OUT/'plan.json')==pin and done['groups']==meta['groups_sha256']
                and cc.record(mod.OUT/'started.json')==dict(plan=pin,atlas=gate),'parent mismatch')
    for t,task in cfg['tasks'].items():
        require(task['channels']==meta['channels'][t] and
                [row['seed'] for row in task['references']]==list(SEEDS),'panel mismatch')
    return cfg,train,gate,meta['groups_sha256']


def plan(gpu,gate,groups):
    modules = (hx,ldc,hx.op,cc,ex,gc,base)
    files = [Path(__file__),*(Path(mod.__file__) for mod in modules)]
    files += [cc.BASE/(k+'.py') for k in ('geometry_response_run','shared_center','hxldc_center')]
    return dict(scope=SCOPE,arms=ARMS,contrasts=FOCAL,controls='all center and matched GPU arms',
                equivalent_ldc=EQUAL,ldc_opts=ldc.ARMS,no_flow_opts=NO_FLOW,
                code={p.name:run.digest(p) for p in files},
                atlas=gate,groups=groups,seeds=SEEDS,references=16,sensors=0,batch=BATCH,
                reference_layout='full exterior',query='complete center cloud in original order',
                timing='single-thread CPU, sum of fit and predict per 16 targets excluding I/O and labels',
                cpu_threads=1,shuffle_offset=1487,
                metric='train-SD standardized object RMSE with equal weight per panel and object',
                gain='one minus primary mean divided by control mean, fraction',
                bootstrap=dict(draws=cc.DRAWS,seed=cc.BOOT,paired='crossed panels and objects',
                               intervals='95% percentile, unadjusted'),
                parent=dict(first=ex.FIRST,extension=base.EXT,control=base.CONTROL,
                            geometry=gc.GEOMETRY,dual=gc.DUAL),
                gpu_manifest_sha256=run.digest(gpu/'manifest.json'))


def predict(task,arm,s,z):
    require(arm in ARMS[task] and set(z)==cc.QUERY and not z['sx'].size and not z['sy'].size
            and len(s['x'])==16 and np.all(s['q']==s['q'][0])
            and not cc.hxldc_center.center(s['q']).any() and cc.hxldc_center.center(z['q']).all(),
            'unexpected references, query or arm')
    if task=='HX':
        return hx.evaluate(s,z,arm)[0]
    if arm not in NO_FLOW:
        return ldc.evaluate(s,z,arm)[0]
    ldc.old.checked(s,z)
    require(s['y'].shape[-1]==3 and np.all(s['y'][...,1:]>=0),'LDC channel schema')
    q,h = ldc.site_fields(s,z,**NO_FLOW[arm])
    return ldc.old.core_continuation(q,z['q'][0].astype(float),h,[False,False,True])


def fit(tmp,cfg,train,queries):
    timings = []
    for task,arms in ARMS.items():
        z = queries[task]
        for i,seed in enumerate(SEEDS):
            s = cc.hxldc_center.reference(train[task][0],seed,'full')
            ref = cfg['tasks'][task]['references'][i]
            ids = ref['indices']
            require(len(ids)==len(set(ids))==16 and ref['seed']==seed
                    and cc.sha(cc.encode(train[task][2][ids].tolist()))==ref['groups_sha256']
                    and all(np.array_equal(s[k],v[ids]) for k,v in train[task][0].items()),
                    'changed reference panel')
            for arm in np.random.default_rng(seed+1487).permutation(arms).tolist():
                wall = cpu = 0.
                parts = []
                for j in range(0,len(z['x']),BATCH):
                    batch = {k:v[j:j+BATCH] for k,v in z.items()}
                    start,tick = perf_counter(),process_time()
                    pred = predict(task,arm,s,batch)
                    cpu += process_time()-tick
                    wall += perf_counter()-start
                    parts.append(pred)
                value = np.concatenate(parts)
                require(list(value.shape)==cfg['tasks'][task]['splits']['test']['y']
                        and np.isfinite(value).all(),'bad prediction')
                path = tmp/f'{task}-{arm}-{seed}.npy'
                with path.open('xb') as f:
                    np.save(f,value,allow_pickle=False)
                timings.append(dict(task=task,seed=seed,model=arm,seconds=wall,cpu_seconds=cpu,
                                    sha256=run.digest(path)))
            print(task,seed,len(arms),'predictions',flush=True)
    validate_timing(timings)
    return timings


def validate_timing(rows):
    expected = {(t,m,s) for t in ARMS for m in ARMS[t] for s in SEEDS}
    got = {(r['task'],r['model'],int(r['seed'])):r for r in rows}
    require(expected==set(got) and len(rows)==len(got),'incomplete or duplicate timing ledger')
    for row in rows:
        require(cc.merge.SHA.fullmatch(row['sha256']) and all(
            np.isfinite(float(row[k])) and float(row[k])>=0 for k in ('seconds','cpu_seconds')),
            'prediction digest or cost')
    for seed in SEEDS:
        for a,b in EQUAL:
            require(got['LDC',a,seed]['sha256']==got['LDC',b,seed]['sha256'],
                    'different equivalent LDC predictions '+b)


def grade(tmp,timings,cfg,train,buffers,groups):
    validate_timing(timings)
    errors = {}
    for t,arms in ARMS.items():
        raw = cc.read_arrays(buffers[t],cfg['tasks'][t]['splits']['test'],['group','y'])
        require(cc.sha(cc.encode(raw['group'].tolist()))==groups[t],'target objects changed')
        y = raw['y']
        a = np.full((len(arms),len(SEEDS),len(y),1+y.shape[-1]),np.nan)
        for row in timings:
            if row['task']!=t:
                continue
            m,s = row['model'],row['seed']
            path = tmp/f'{t}-{m}-{s}.npy'
            require(run.digest(path)==row['sha256'],'prediction changed')
            a[arms.index(m),SEEDS.index(s)] = cc.losses(np.load(path,allow_pickle=False),y,train[t][1])
        require(np.isfinite(a).all(),'incomplete errors')
        errors[t] = a
    return errors


def score(root,atlas,audit,gpu,pin):
    cfg,train,gate,groups = gate_check(root,atlas,audit,gpu)
    raw = (OUT/'plan.json').read_bytes()
    require(cc.sha(raw)==pin and raw==cc.encode(plan(gpu,gate,groups)),'changed exploratory plan')
    require({p.name for p in OUT.iterdir()}=={'plan.json'},'already used')
    with tempfile.TemporaryDirectory(dir=OUT) as scratch:
        cc.check_threads()
        cc.create(OUT/'started.json',dict(plan=pin,atlas=gate,scope=SCOPE))
        queries,buffers = cc.target_inputs(root,cfg,train)
        tmp = Path(scratch)
        timings = fit(tmp,cfg,train,queries)
        cc.check_threads()
        _,_,again,objects = gate_check(root,atlas,audit,gpu)
        require(raw==cc.encode(plan(gpu,again,objects)) and raw==(OUT/'plan.json').read_bytes(),
                'code, input or audit changed')
        # Decode target labels only after all predictions are written and checked.
        errors = grade(tmp,timings,cfg,train,buffers,groups)
    cc.table(OUT/'timing.csv',timings)
    with (OUT/'errors.npz').open('xb') as f:
        np.savez_compressed(f,**errors)
    files = ('plan.json','started.json','timing.csv','errors.npz')
    cc.create(OUT/'complete.json',dict(groups=groups,scope=SCOPE,
              sha256={name:run.digest(OUT/name) for name in files}))


def contrasts(t,names,values,channels,n=cc.DRAWS):
    """All prespecified focal contrasts share each crossed bootstrap draw."""
    m,s,g,c = values.shape
    require((m,s,c)==(len(names),len(SEEDS),1+len(channels)),'wrong dimensions')
    draws = base.boot(values.transpose(0,3,1,2).reshape(m*c,s,g),n).reshape(n,m,c)
    require(draws.min()>0 and np.isfinite(draws).all(),'undefined gain')
    avg = values.mean((1,2))
    for model in FOCAL[t]:
        i = names.index(model)
        lo,hi = np.percentile(1.-draws[:,i:i+1]/draws,[2.5,97.5],axis=0)
        for j,other in enumerate(names):
            if i==j:
                continue
            for k in range(c):
                diff = values[j,:,:,k]-values[i,:,:,k]
                per_seed = diff.mean(1)
                yield dict(system=t,model=model,control=other,
                           metric='rmse' if k==0 else f'channel{k-1}',
                           source_channel='' if k==0 else channels[k-1],
                           rmse=avg[i,k],control_rmse=avg[j,k],gain=1.-avg[i,k]/avg[j,k],
                           lo=lo[j,k],hi=hi[j,k],seed_wins=int((per_seed>0).sum()),
                           seed_ties=int((per_seed==0).sum()),seeds=s,
                           target_wins=int((diff.mean(0)>0).sum()),targets=g,
                           stable=bool((per_seed.sum()-per_seed>0).all()))


def core_inputs(gpu):
    files = {'gpu/'+k:run.digest(gpu/k) for k in ('manifest.json','errors.npz')}
    for mod in (gc.center_geometry,gc.center_dual):
        for k in ('complete.json','plan.json','started.json','errors.npz','timing.csv'):
            files[mod.OUT.name+'/'+k] = run.digest(mod.OUT/k)
    return files


def core_load(gpu,gate,groups):
    """Fixed subset available while slower earlier appendices finish."""
    arrays,timings = {},{}
    cfg = cc.record(cc.OUT/'plan.json')
    meta = cc.record(gpu/'manifest.json')
    require(run.digest(cc.OUT/'plan.json')==ex.FIRST and meta['groups_sha256']==groups
            and meta['models']==ex.NETS and meta['seeds']==list(SEEDS)
            and meta['formal']['audit_sha256']==gate['audit_sha256']
            and meta['errors_sha256']==run.digest(gpu/'errors.npz')
            and meta['plan_sha256']==ex.FIRST
            and meta['trainer_sha256']==cc.record(ex.OUT/'plan.json')['code']['recovery/center_gpu.py']
            and meta['score_sha256']=='912d9705c2763cb5f91ce5a5af04ef17d678517943f4b49474420f6f03b47db6'
            and meta['records_sha256']==cc.sha(cc.encode(meta['records'])),'GPU export')
    folders = []
    for mod,pin in ((gc.center_geometry,gc.GEOMETRY),(gc.center_dual,gc.DUAL)):
        done = cc.record(mod.OUT/'complete.json')
        base.checked(mod.OUT,done['sha256'],['plan.json','started.json','timing.csv','errors.npz'])
        require(run.digest(mod.OUT/'plan.json')==pin and done['groups']==groups
                and cc.record(mod.OUT/'started.json')==dict(plan=pin,atlas=gate)
                and cc.record(mod.OUT/'plan.json')['arms']==list(mod.ARMS),'prior ordering')
        folders.append((mod.OUT,mod.ARMS))
        with (mod.OUT/'timing.csv').open(encoding='utf8',newline='') as f:
            for row in csv.DictReader(f):
                key = row['task'],row['model'],int(row['seed'])
                require(key not in timings,'duplicate timing')
                timings[key] = dict(fit_predict_cpu_s=float(row['cpu_seconds']),
                                    fit_predict_wall_s=float(row['seconds']))
    for t in ARMS:
        names,chunks = [],[]
        n,_,c = cfg['tasks'][t]['splits']['test']['y']
        require(meta['channels'][t]==cfg['tasks'][t]['channels'],'GPU channels')
        for folder,arms in folders+[(gpu,ex.NETS)]:
            with np.load(folder/'errors.npz',allow_pickle=False) as data:
                x = data[t]
            require(x.shape==(len(arms),len(SEEDS),n,c+1) and (x>=0).all() and np.isfinite(x).all(),
                    'bad prior loss array')
            names.extend(arms)
            chunks.append(x)
        arrays[t] = names,np.concatenate(chunks)
        gc.check_prior(t,*arrays[t])
        for model in ex.NETS:
            name,budget = model.split('.')
            for seed in SEEDS:
                key = f'{t}.{name}.{seed}.{budget}'
                rec = meta['records'][key]
                require(rec['key']==key and (rec['steps']==2000 if budget=='updates'
                        else 90<=rec['seconds']<93),'GPU timing')
                timings[t,model,seed] = dict(gpu_train_s=rec['seconds'],
                     gpu_infer_s=rec['inference_seconds'],steps=rec['steps'],params=rec['params'])
    gc.check_gpu(meta,cfg,arrays)
    require(set(timings)=={(t,m,s) for t,(names,_) in arrays.items() for m in names for s in SEEDS},
            'prior timing coverage')
    return arrays,timings


def report(gpu,pin,core=False):
    dest = OUT/('matched' if core else 'comparison')
    done = cc.record(OUT/'complete.json')
    base.checked(OUT,done['sha256'],['plan.json','started.json','timing.csv','errors.npz'])
    gate = cc.record(cc.OUT/'started.json')['atlas']
    groups = cc.record(gc.center_geometry.OUT/'complete.json')['groups']
    require(done['scope']==SCOPE and done['groups']==groups
            and run.digest(OUT/'plan.json')==pin
            and (OUT/'plan.json').read_bytes()==cc.encode(plan(gpu,gate,groups))
            and cc.record(OUT/'started.json')==dict(plan=pin,atlas=gate,scope=SCOPE),'run mismatch')
    inputs = core_inputs if core else gc.inputs
    before = inputs(gpu)
    arrays,timing = core_load(gpu,gate,groups) if core else gc.load(gpu)
    with (OUT/'timing.csv').open(encoding='utf8',newline='') as f:
        rows = list(csv.DictReader(f))
    validate_timing(rows)
    for r in rows:
        key = r['task'],r['model'],int(r['seed'])
        require(key not in timing,'conflicting timing key')
        timing[key] = dict(fit_predict_cpu_s=float(r['cpu_seconds']),fit_predict_wall_s=float(r['seconds']))
    paired = []
    tasks = cc.record(cc.OUT/'plan.json')['tasks']
    with np.load(OUT/'errors.npz',allow_pickle=False) as data:
        for t,(names,old) in arrays.items():
            a = data[t]
            require(a.shape==(len(ARMS[t]),*old.shape[1:]) and np.isfinite(a).all() and (a>=0).all()
                    and not set(names).intersection(ARMS[t]),'invalid appended ledger')
            if t=='LDC':
                for m,k in EQUAL:
                    require(np.array_equal(a[ARMS[t].index(m)],a[ARMS[t].index(k)]),
                            'equivalent LDC errors differ')
            names = names+list(ARMS[t])
            values = np.concatenate((old,a))
            arrays[t] = names,values
            paired.extend(contrasts(t,names,values,tasks[t]['channels']))
    models = base.panels(arrays,timing)
    for row in models:
        row['source'] = 'post_hoc' if row['model'] in ARMS[row['system']] else 'earlier'
    keys = list(dict.fromkeys(k for row in models for k in row))
    models = [{k:r.get(k,'') for k in keys} for r in models]
    require(before==inputs(gpu),'prior ledgers changed')
    base.checked(OUT,done['sha256'],['plan.json','started.json','timing.csv','errors.npz'])
    dest.mkdir(exist_ok=False)
    cc.table(dest/'models.csv',models)
    cc.table(dest/'paired.csv',paired)
    cc.create(dest/'complete.json',dict(scope=SCOPE,plan=pin,earlier=before,
              controls='geometry, dual and GPU' if core else 'all appendices and GPU',
              new=run.digest(OUT/'complete.json'),sha256={name:run.digest(dest/name)
              for name in ('models.csv','paired.csv')}))
    print(SCOPE,len(models),'models',len(paired),'paired comparisons')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['seal','score','report','matched'])
    p.add_argument('--root',type=Path)
    p.add_argument('--atlas-run',type=Path)
    p.add_argument('--audit',type=Path)
    p.add_argument('--gpu',type=Path,required=True)
    p.add_argument('--sha256')
    a = p.parse_args()
    with cc.threadpoolctl.threadpool_limits(limits=1):
        cc.check_threads()
        if a.action in ('report','matched'):
            report(a.gpu,a.sha256,a.action=='matched')
        elif a.action=='score':
            score(a.root,a.atlas_run,a.audit,a.gpu,a.sha256)
        else:
            _,_,gate,groups = gate_check(a.root,a.atlas_run,a.audit,a.gpu)
            OUT.mkdir(exist_ok=False)
            cc.create(OUT/'plan.json',plan(a.gpu,gate,groups))
            print(SCOPE,run.digest(OUT/'plan.json'))


if __name__=='__main__':
    main()
