"""Independent, development-informed extension. Preserves the first locked appendix."""
import argparse
import time
import tempfile
from pathlib import Path

from . import center_confirm as cc
from . import hx_swirl, cavity_core, shared_center
from .center_confirm import np, threadpoolctl, sha, encode, require, run, SEEDS, BATCH

FIRST = 'bb15ace8168d308ab57f1b43a5799096f8e8d63541e85d7f9ddbdbef9e6df2f6'
OUT = cc.OUT.parent/'center_extension'
MODELS = {'HX': ('shared','head','mirror','split_kernel','wall_only','shuffled_speed','no_layer'),
          'LDC': ('shared','quadratic','difference','end','linear_only','no_offset','no_amplitude')}
CONTROLS = {'HX': 'no_mode', 'LDC':'lag_auto_pair'}
NETS = [f'{m}.{b}' for b in ('updates','clock') for m in
        ('FNO','CNO','DeepONet','GINO','Transolver','GlobalGaussian','QPE','NoCompression')]


def predict(task, name, s, z):
    require(name in MODELS[task] and set(z)==cc.QUERY and not z['sy'].size
            and not z['sx'].size and not cc.hxldc_center.center(s['q']).any()
            and cc.hxldc_center.center(z['q']).all(), 'bad inputs')
    if name=='shared':
        return shared_center.predict(s,z)
    if task=='HX':
        return hx_swirl.predict(s,z,name)[0]
    options = {'quadratic': {}, 'difference':dict(style='lag'), 'end':dict(style='end'),
               'linear_only':dict(harmonics=False), 'no_offset':dict(offset=False),
               'no_amplitude':dict(amplitude=False)}
    return cavity_core.predict(s,z,**options[name])


def policy():
    files = [Path(m.__file__) for m in (hx_swirl, cavity_core, shared_center)]
    files += [Path(__file__),cc.BASE.parent/'recovery'/'center_gpu.py']
    return dict(parent=FIRST, models=MODELS, sites=16, seeds=SEEDS, sensor_count=0,
                batch=BATCH, comparison='same references and targets, separate compute',
                shared_comparators=['adaptive','previous primary','all neural methods by budget'],
                specialist_comparators={'head':'mirror','quadratic':'lag_auto_pair'},
                specialist_scope='fixed geometries with hand-selected input and response priors',
                nets=NETS, previous=CONTROLS, bootstrap=607, repeats=10000,
                code={p.relative_to(cc.BASE.parent).as_posix():run.digest(p) for p in files})


def seal(root):
    cc.locked(root,FIRST)
    OUT.mkdir(exist_ok=False)
    cc.create(OUT/'plan.json',policy())
    print('Extension only. Retain this digest',run.digest(OUT/'plan.json'))


def verify(root,expected):
    raw=(OUT/'plan.json').read_bytes()
    require(sha(raw)==expected and raw==encode(policy()),'extension plan changed')
    origin,training=cc.prepare_inputs(root)
    require(sha(origin)==FIRST and (cc.OUT/'plan.json').read_bytes()==origin,'parent drift')
    return cc.record(cc.OUT/'plan.json'),training


def fit_all(tmp, queries, training):
    times=[]
    for task,arms in MODELS.items():
        yshape=(*queries[task]['q'].shape[:2], training[task][0]['y'].shape[-1])
        for seed in SEEDS:
            s=cc.hxldc_center.reference(training[task][0],seed,'full')
            for model in np.random.default_rng(seed+500).permutation(arms).tolist():
                path=tmp/f'{task}-{model}-{seed}.npy'
                pred=np.lib.format.open_memmap(path,mode='w+',dtype='float64',shape=yshape)
                elapsed=cpu=0.
                for i in range(0,yshape[0],BATCH):
                    z={k:v[i:i+BATCH] for k,v in queries[task].items()}
                    t=time.perf_counter()
                    a=time.process_time()
                    result=predict(task,model,s,z)
                    cpu+=time.process_time()-a
                    elapsed+=time.perf_counter()-t
                    require(result.shape==pred[i:i+BATCH].shape and np.isfinite(result).all(),'prediction')
                    pred[i:i+BATCH]=result
                pred.flush()
                del pred
                times.append(dict(task=task,model=model,seed=seed,seconds=elapsed,cpu_seconds=cpu,
                                  sha256=run.digest(path)))
                print(task,seed,model,round(elapsed,3),flush=True)
    return times


def grade(tmp,times,plan,training,buffers):
    results={}
    hashes={}
    for t,arms in MODELS.items():
        arrays=cc.read_arrays(buffers[t],plan['tasks'][t]['splits']['test'],['y','group'])
        y=arrays['y']
        hashes[t]=sha(encode(arrays['group'].tolist()))
        errors=np.full((len(arms),len(SEEDS),len(y),y.shape[-1]+1),np.nan)
        for row in times:
            if row['task']!=t:
                continue
            model,seed=row['model'],row['seed']
            path=tmp/f'{t}-{model}-{seed}.npy'
            require(run.digest(path)==row['sha256'],'prediction changed')
            value=cc.losses(np.load(path,allow_pickle=False),y,training[t][1])
            errors[arms.index(model),SEEDS.index(seed)]=value
        require(np.isfinite(errors).all(),'missing or nonfinite result')
        results[t]=errors
    return results,hashes


def score(root,expected,atlas,audit):
    plan,training=verify(root,expected)
    gate=cc.receipt_gate(atlas,audit)
    require({p.name for p in OUT.iterdir()}=={'plan.json'},'used extension')
    with threadpoolctl.threadpool_limits(limits=1):
        cc.check_threads()
        cc.create(OUT/'started.json',dict(plan=expected,atlas=gate))
        queries,buffers=cc.target_inputs(root,plan,training)
        with tempfile.TemporaryDirectory(dir=OUT) as tmp:
            tmp=Path(tmp)
            timing=fit_all(tmp,queries,training)
            cc.check_threads()
            verify(root,expected)
            require(cc.receipt_gate(atlas,audit)==gate,'changed audit')
            errors,groups=grade(tmp,timing,plan,training,buffers)
        cc.table(OUT/'timing.csv',timing)
        with (OUT/'errors.npz').open('xb') as f:
            np.savez_compressed(f,**errors)
        cc.create(OUT/'complete.json',dict(groups=groups,
                  sha256={f:run.digest(OUT/f) for f in ('plan.json','started.json','errors.npz','timing.csv')}))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['seal','check','score'])
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--sha256')
    p.add_argument('--atlas-run',type=Path)
    p.add_argument('--audit',type=Path)
    a=p.parse_args()
    if a.action=='seal':
        seal(a.root)
    elif a.action=='check':
        verify(a.root,a.sha256)
        print('extension verified')
    else:
        score(a.root,a.sha256,a.atlas_run,a.audit)


if __name__=='__main__':
    main()
