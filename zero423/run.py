"""Single command coordinator. Run as python zero423/run.py --help from repo root."""
import os
for v in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(v,'1')
import sys, argparse, math, json, time, subprocess, traceback, contextlib
from pathlib import Path
import multiprocessing as mp
from queue import Empty
from types import SimpleNamespace
import numpy as np
import torch
from schedule import design
from episodes import digest,require
from engine import dump,load,fit,final_score,XC

HERE=Path(__file__).resolve().parent
BUDGET={'LDC':42,'LC':168,'LR':42,'HX':40,'AR':256,'AR0':256,'AG':256,'AA':256,'CH':64,'LK':3}
CODE=['run.py','schedule.py','engine.py','network.py','episodes.py','conditional_layer.py','baselines.py','report.py','cht/score.py','tree_job.py','lake_metric.py']


def cli():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['audit','smoke','train','all','score'])
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--stage',choices=['core','full'],default='full')
    p.add_argument('--devices',default='0,1,2,3',help='Visible CUDA ordinals, or cpu for local validation')
    p.add_argument('--tasks',nargs='+',help='Explicit task subset; marked partial')
    p.add_argument('--methods',nargs='+')
    p.add_argument('--seeds',type=int,nargs='+')
    p.add_argument('--steps',type=int,default=5000)
    p.add_argument('--validate',type=int,default=500)
    p.add_argument('--val-cases',type=int,default=0,help='0 evaluates all validation cases')
    p.add_argument('--batch',type=int,default=8)
    p.add_argument('--queries',type=int,default=512)
    p.add_argument('--support',type=int,default=4)
    p.add_argument('--support-points',type=int,default=64)
    p.add_argument('--chunk',type=int,default=16384,help='Evaluation-only query chunk, reduce on small GPUs')
    p.add_argument('--width',type=int,default=64)
    p.add_argument('--lr',type=float,default=.001)
    p.add_argument('--bf16',action='store_true')
    p.add_argument('--generate-ch',action='store_true',help='Create CH only if absent (after all other tasks pass preflight)')
    p.add_argument('--no-tune',action='store_true',help='Exploratory run without validation LR comparison')
    p.add_argument('--demo',action='store_true',help='Only for synthetic/diagnostic inputs, separate from production')
    p.add_argument('--max-hours',type=float,default=0,help='Stop dispatch before this wall limit; never cuts test rows')
    a=p.parse_args()
    a.data,a.out=a.data.resolve(),a.out.resolve()
    if a.action=='smoke':
        a.steps=min(a.steps,5)
        a.width=min(a.width,32)
        a.validate=a.steps
        a.val_cases=2
        a.seeds=a.seeds or [13]
        a.batch=min(a.batch,2)
        a.no_tune=True
    if min(a.steps,a.validate,a.batch,a.support,a.queries,a.chunk,a.width,a.support_points,a.lr)<=0 or a.val_cases<0 or a.width%8:
        p.error('invalid positive settings or width not divisible by 8')
    if a.demo and a.action not in ('smoke','audit') and not a.tasks:
        p.error('choose explicit diagnostic tasks')
    return a


def rows_for(a):
    rows=design()
    for k,sel in [('task',a.tasks),('method',a.methods),('seed',a.seeds)]:
        if sel:
            require(set(sel)<={r[k] for r in rows},f'unknown {k}')
            rows=[r for r in rows if r[k] in sel]
    if a.stage=='core':rows=[r for r in rows if r['stage']==1]
    require(rows and (not a.tasks or set(a.tasks)=={r['task'] for r in rows}),'empty or inconsistent selection')
    return rows


def inspect_data(root,task,smoke,demo):
    p=root/task
    meta=load(p/'provenance.json')
    require(meta['task']==task,'manifest task')
    partial=any(meta.get(k,False) for k in ('smoke','smoke_only','diagnostic'))
    require(not partial or smoke or demo,task+' has only diagnostic samples')
    seen=set()
    names=['train','val'] if smoke else ['train','val','test']
    if not smoke:
        names.extend(sorted(set(meta['splits'])-set(names)))
    for split in names:
        info=meta['splits'][split]
        h=info['sha256']
        if isinstance(h,dict):
            require(set(h)=={f.name for f in (p/split).glob('*.npy')},'incomplete array manifest')
            for key,value in h.items():
                require(digest(p/split/key)==value,'npy digest '+key)
            ids=np.load(p/split/'group.npy',allow_pickle=False)
            shape=np.load(p/split/'y.npy',mmap_mode='r',allow_pickle=False).shape
        else:
            file=p/(split+'.npz')
            require(digest(file)==h,task+' '+split+' file digest')
            with np.load(file,allow_pickle=False) as z:
                ids=z['group']
                shape=info.get('y',())
        if split in ('train','val','test','confirm'):
            require(len(ids)>0 and not set(ids)&seen,task+' group overlap at '+split)
            seen.update(ids)
        if split in ('train','val') and task in BUDGET:
            require(len(shape)==3 and shape[1]==BUDGET[task],task+' supervision count')
    if not smoke:
        for k,h in meta.get('views',{}).items():require(digest(p/k)==h,k)
        for f in [*p.glob('test_*.npz'),*p.glob('*view_*.npz'),*p.glob('confirm.npz'),*p.glob('ood.npz')]:
            if f.name=='test_transport.npz':
                require(meta.get('test_transport_sha256')==digest(f),'transport hash')
            else:require(f.name in meta.get('views',{}) or f.stem in names,'unlisted '+f.name)
    return digest(p/'provenance.json')


def audit(a,rows):
    tasks={r['task'] for r in rows}
    if 'XC' in tasks:
        tasks.remove('XC')
        tasks.update(XC)
        if a.action!='smoke':tasks.add('RD')
    hashes,errors={},{}
    for t in sorted(tasks):
        try:
            hashes[t]=inspect_data(a.data,t,a.action=='smoke',a.demo)
        except Exception as e:
            errors[t]=str(e)
    if any(r['method']=='XGB' for r in rows):
        try:subprocess.run([sys.executable,'-c','import xgboost'],check=True)
        except Exception as e:errors['XGB']=str(e)
    return hashes,errors


def active_devices(a):
    if a.devices=='cpu':return ['cpu']
    tokens=a.devices.split(',')
    ids=list(map(int,tokens))
    require(len(set(ids))==len(ids) and all(0<=i<torch.cuda.device_count() for i in ids),
            'CUDA allocation does not match --devices')
    for i in ids:
        if a.bf16:
            with torch.cuda.device(i): require(torch.cuda.is_bf16_supported(),'BF16 not supported')
    return ['cuda:'+str(i) for i in ids]


def valid_fit(folder):
    rec=load(folder/'fit.json')
    require(digest(folder/rec['checkpoint'])==rec['sha256'],'invalid fit receipt')
    return rec


def one(row,a,d,phase):
    folder=a.out/row['run']
    if row['method']=='XGB':
        receipt=folder/('scores.json' if phase=='score' else 'fit.json')
        if not receipt.exists():
            subprocess.run([sys.executable,'-B',str(HERE/'tree_job.py'),phase,str(a.data),
                           str(folder),str(row['seed']),str(a.steps)],check=True)
        model=valid_fit(folder)
        if phase=='score':
            require(load(receipt)['checkpoint_sha256']==model['sha256'],'tree score mismatch')
        return
    if phase=='score':
        frozen=load(a.out/'freeze.json')['models']
        if (folder/'scores.json').exists():
            require(load(folder/'scores.json')['checkpoint_sha256']==frozen[row['run']]['sha256'],'score mismatch')
        else:final_score(row,folder,a,d,frozen)
        return
    if (folder/'fit.json').exists():
        valid_fit(folder)
        return
    if d.type=='cuda':torch.cuda.reset_peak_memory_stats(d)
    recipe=SimpleNamespace(**vars(a))
    if not a.no_tune and row['method']!='XGB':
        plan=a.out/'tune'/(row['task']+'-'+row['method'])
        selection=plan/'winner.json'
        if not selection.exists():
            candidates=[]
            for i,lr in enumerate([a.lr,.3*a.lr]):
                trial=SimpleNamespace(**vars(a))
                trial.steps=max(1,a.steps//8)
                trial.validate=trial.steps
                trial.lr=lr
                dest=plan/str(i)
                info=valid_fit(dest) if (dest/'fit.json').exists() else fit(row,dest,trial,d)
                candidates.append(dict(lr=lr,score=info['history'][-1]['score']))
            dump(selection,dict(lr=min(candidates,key=lambda x:x['score'])['lr'],trials=candidates))
        recipe.lr=load(selection)['lr']
    fit(row,folder,recipe,d)


def worker(device,a,phase,queue,deadline):
    torch.set_num_threads(1)
    if device.startswith('cuda'):
        # Bind each process to a single physical device before its first CUDA operation.
        orig=os.environ.get("CUDA_VISIBLE_DEVICES")
        pos=int(device.split(':')[1])
        os.environ['CUDA_VISIBLE_DEVICES']=orig.split(',')[pos] if orig else str(pos)
        torch.cuda.set_device(0)
        dev=torch.device('cuda:0')
    else:dev=torch.device('cpu')
    while time.time()<deadline:
        group=queue.get()
        if group is None:return
        for row in group:
            if time.time()>=deadline:return
            start=time.time()
            try:
                d=torch.device('cpu') if row['device']=='cpu' else dev
                one(row,a,d,phase)
                print(f"{phase} {row['run']} {device} {time.time()-start:.1f}s",flush=True)
            except Exception:
                dump(a.out/('error-'+row['run']+'.json'),dict(phase=phase,error=traceback.format_exc()))
                raise


def dispatch(a,rows,phase,devices,deadline):
    # First seed for each recipe completes LR selection before later seeds.
    ctx=mp.get_context("spawn")
    extra=[]
    cpu=[r for r in rows if r['device']=='cpu']
    if cpu and devices!=['cpu']:
        q=ctx.Queue()
        for r in cpu:q.put([r])
        q.put(None)
        proc=ctx.Process(target=worker,args=('cpu',a,phase,q,deadline))
        proc.start()
        q.cancel_join_thread()
        extra.append(proc)
    queue=ctx.Queue()
    grouped={}
    for row in rows:
        if extra and row['device']=='cpu':continue
        key=(row['task'],row['method']) if phase=='fit' and not a.no_tune else row['run']
        grouped.setdefault(key,[]).append(row)
    if not grouped and not extra:return
    for group in sorted(grouped.values(),key=lambda rr:-sum(r['mid_min'] for r in rr)):
        queue.put(group)
    jobs=extra
    for device in devices[:len(grouped)]:
        queue.put(None)
        p=ctx.Process(target=worker,args=(device,a,phase,queue,deadline))
        p.start()
        jobs.append(p)
    queue.cancel_join_thread()
    for job in jobs:job.join()
    require(all(p.exitcode==0 for p in jobs),f'worker failure {[p.exitcode for p in jobs]}, inspect error-*.json and resume unchanged')
    key='fit.json' if phase=='fit' else 'scores.json'
    require(all((a.out/r['run']/key).is_file() for r in rows),'dispatch limit reached, resume same command')


@contextlib.contextmanager
def exclusive(path):
    with path.open('a+b') as f:
        if os.name=='nt':
            import msvcrt
            f.seek(0)
            msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield


def execute(a):
    start=time.time()
    deadline=start+a.max_hours*3600 if a.max_hours else math.inf
    rows=rows_for(a)
    hashes,errors=audit(a,rows)
    if a.action=='audit':
        print(json.dumps(dict(selected=len(rows),verified=sorted(hashes),errors=errors),indent=2))
        return 2 if errors else 0
    devices=active_devices(a)
    if a.generate_ch and set(errors)=={'CH'} and not (a.data/'CH').exists():
        require(a.action in ('train','all') and a.devices!='cpu' and not a.demo,'CH production generation needs GPU')
        env=dict(os.environ)
        if 'CUDA_VISIBLE_DEVICES' in env:
            visible=env['CUDA_VISIBLE_DEVICES'].split(',')
            env['CUDA_VISIBLE_DEVICES']=','.join(visible[int(i)] for i in a.devices.split(','))
        else:env['CUDA_VISIBLE_DEVICES']=a.devices
        subprocess.run([sys.executable,'-m','torch.distributed.run','--standalone',
            '--nproc-per-node='+str(len(devices)),'-m','zero423.cht.generate','--root',str(a.data),
            '--device','cuda'],env=env,cwd=HERE.parent,check=True)
        hashes,errors=audit(a,rows)
    require(not errors,json.dumps(errors,indent=2))
    config={k:v for k,v in vars(a).items() if k not in ('data','out','action','devices','max_hours','generate_ch')}
    signature=dict(runs=[r['run'] for r in rows],smoke=a.action=='smoke',config=config,data=hashes,
                   code={k:digest(HERE/k) for k in CODE})
    design_file=a.out/'manifest.json'
    if design_file.exists():
        require(load(design_file)==signature,'different data, code or parameters; choose another --out')
    else:
        require(not any(p.name!='.lock' for p in a.out.iterdir()),'not an empty experiment folder')
        dump(design_file,signature)
    freeze=a.out/'freeze.json'
    if not freeze.exists():
        require(a.action!='score','missing global freeze')
        pilot=[r for r in rows if r['order']=='dev']
        dispatch(a,pilot,'fit',devices,deadline)
        if pilot:
            timing={r['run']:valid_fit(a.out/r['run'])['seconds'] for r in pilot}
            with (a.out/'pilot.csv').open("w",encoding="utf8") as f:
                print("task,method,minutes",file=f)
                for r in pilot:print(r['task'],r['method'],timing[r['run']]/60,sep=",",file=f)
            dump(a.out/'pilot.json',timing)
        for stage in (1,2):
            dispatch(a,[r for r in rows if r['stage']==stage and r not in pilot],'fit',devices,deadline)
        if a.action=='smoke':
            print('Development check complete. No test scores or production freeze.')
            return 0
        current,errors=audit(a,rows)
        require(not errors and current==hashes,'data changed during fit')
        records={r['run']:valid_fit(a.out/r['run']) for r in rows}
        dump(freeze,dict(models=records,manifest_sha256=digest(design_file)))
    seal=load(freeze)
    require(seal['manifest_sha256']==digest(design_file) and sorted(seal['models'])==sorted(signature['runs']),'freeze mismatch')
    for row in rows:
        require(valid_fit(a.out/row['run'])==seal['models'][row['run']],'post-freeze change')
    if a.action in ('all','score'):
        dispatch(a,rows,'score',devices,deadline)
        from report import summarize
        summarize(a.out,rows)
    return 0


if __name__=='__main__':
    a=cli()
    if a.action=='audit':sys.exit(execute(a))
    a.out.mkdir(exist_ok=True,parents=True)
    with exclusive(a.out/'.lock'):sys.exit(execute(a))
