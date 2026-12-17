"""Audited recovery of settled Atlas GlobalGaussian non-finite norm failures.

Run from the shared experiment root. Never starts any coordinator or queue.
  python -B atlas_recover_advice.py inspect
  python -B atlas_recover_advice.py prepare
  python -B atlas_recover_advice.py migrate

Use bridge_lanes.py worker + resume with PYTHONPATH=$PWD/src_gg and run_gg.
The original deployment and all its outputs remain intact. A new independent
global freeze is mandatory. No failed optimizer state or score is imported.
"""
import argparse
import csv
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time


TRAIN = "d22fa57947ee5ada69ec0672d7bfbfaa0b9f2a3bbdc3e44c3e9851c913e8499c"
NORMAL = "ee00d5622137c1aa826329c3f15eb0364437cc7712130b09a4cbea9826183fed"
GG = "d33a74c96c764fb3c993db234fcecd937464e7b641a3b1636097e88998e15945"
KEY = "atlas/train.py"
MARK = b'torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)'
PATCH = b'_clip_atlas(params, model, sample, row, step, out)'
HELPER = r'''


def _clip_atlas(params, model, sample, row, step, out):
    """Use original path unless the total gradient norm was non-finite."""
    try:
        return torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
    except RuntimeError as exc:
        if (row['model']!='GlobalGaussian' or row['track']=='exposure' or
                'non-finite' not in str(exc) or 'norm' not in str(exc)):
            raise
        original_error = str(exc)
    import copy
    import types
    import torch.nn.functional as F
    key=row['id']
    def log(kind, **kw):
        rec=dict(key=key,step=step,action=kind,**kw)
        # One writer per manifest row. Preserve attempts across resumes.
        with (out/('numerics-'+key+'.jsonl')).open('a', encoding='utf8') as f:
            print(json.dumps(rec,allow_nan=False),file=f,flush=True)
        print('NUMERICS',key,step,kind,flush=True)
    def norm64(grads):
        norms=[torch.linalg.vector_norm(g.detach(),dtype=torch.float64)
               for g in grads if g is not None]
        return torch.linalg.vector_norm(torch.stack(norms))
    gn=norm64([p.grad for p in params])
    if torch.isfinite(gn):
        # All entries finite. Preserve PyTorch's L2 clip coefficient and eps.
        scale=(1./(gn+1e-6)).clamp(max=1.)
        with torch.no_grad():
            for p in params:
                if p.grad is not None:
                    p.grad.copy_(p.grad.double()*scale)
        log('finite_entries_fp64_norm',norm=float(gn))
        return gn
    bad=[name for name,p in model.named_parameters()
         if p.grad is not None and not torch.isfinite(p.grad).all()]
    if not all(torch.isfinite(p).all() for p in params):
        log('invalid_parameters',bad=bad)
        raise ArithmeticError('nonfinite parameters, stopping '+key)
    # No optimizer update has occurred. Replay this exact sample in FP64
    # in a private model. Never lower the learning rate or skip a new step.
    # All GG layers are deterministic (dropout=0). Retain padded-mask types.
    trial=copy.deepcopy(model).double()
    trial.zero_grad(set_to_none=True)
    gg=trial.model.net
    def dist64(self,x,width):
        a=x.unflatten(-1,(width,self.rank+2))
        return a[...,0],F.softplus(a[...,1])+1e-3,a[...,2:]/self.rank**.5
    gg._dist=types.MethodType(dist64,gg)
    def dbl(x):
        return x.double() if torch.is_tensor(x) and x.is_floating_point() else x
    b,*fields=sample
    batch=({k:dbl(v) for k,v in b.items()},*map(dbl,fields))
    value=loss_on(trial,batch)
    if not torch.isfinite(value):
        log('failed_replay_loss',bad=bad)
        raise RuntimeError(original_error)
    value.backward()
    other=dict(trial.named_parameters())
    grads=[other[name].grad for name,p in model.named_parameters() if p.requires_grad]
    replay=norm64(grads)
    if not torch.isfinite(replay):
        log('failed_replay_gradient',bad=bad)
        raise RuntimeError(original_error)
    scale=(1./(replay+1e-6)).clamp(max=1.)
    with torch.no_grad():
        for name,p in model.named_parameters():
            if p.requires_grad:
                g=other[name].grad
                p.grad=None if g is None else (g*scale).to(p)
    log('same_batch_fp64',bad=bad,norm=float(replay),loss=float(value.detach()))
    return replay
'''


def require(test, reason):
    if not test:
        raise ValueError(reason)


def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1<<20), b""):
            h.update(b)
    return h.hexdigest()


def read(p):
    require(p.is_file() and not p.is_symlink(), "missing or unsafe file "+str(p))
    return json.loads(p.read_text(encoding="utf8"))


def patched(data):
    require(hashlib.sha256(data.replace(b'\r\n',b'\n')).hexdigest()==NORMAL and
            data.count(MARK)==1,"unexpected train implementation")
    new=data.replace(MARK,PATCH)+HELPER.encode()
    compile(new,KEY,'exec')
    return new


def tree(root):
    files={}
    for package in ('atlas','zero423'):
        d=root/package
        require(d.is_dir() and not d.is_symlink(),'package '+package)
        for p in d.rglob('*'):
            require(not p.is_symlink(),'symlink '+str(p))
            if p.suffix=='.py':
                files[p.relative_to(root).as_posix()]=sha(p)
    return files


def verify_src(a):
    lock=read(a.prior/'stream_lock.json')
    before=tree(a.prior_code)
    require(before==lock['code'],'prior source drift')
    require(sha(a.prior_code/'atlas/matrix.csv')==lock['manifest'],'matrix drift')
    op=(a.prior_code/'atlas/baseline_operators.py').read_bytes()
    require(hashlib.sha256(op.replace(b'\r\n',b'\n')).hexdigest()==GG,'operator digest')
    b=patched((a.prior_code/KEY).read_bytes())
    return lock,dict(before,**{KEY:hashlib.sha256(b).hexdigest()}),b


def prepare(a):
    lock,expected,b=verify_src(a)
    if not a.code.exists():
        with tempfile.TemporaryDirectory(dir=a.code.parent,prefix='.gg-src-') as tmp:
            dest=Path(tmp)/'code'
            for rel in [*lock['code'],'atlas/matrix.csv']:
                p=dest/rel
                p.parent.mkdir(exist_ok=True,parents=True)
                if rel==KEY:
                    p.write_bytes(b)
                else:
                    shutil.copyfile(a.prior_code/rel,p)
            require(tree(dest)==expected,'failed staged source audit')
            require(not os.path.lexists(a.code),'code destination exists')
            dest.rename(a.code)
    require(tree(a.code)==expected and sha(a.code/'atlas/matrix.csv')==lock['manifest'],
            'new source mismatch')
    print('SOURCE',a.code,'train.py',lock['code'][KEY],expected[KEY],flush=True)


def inspect(a):
    prior=a.prior
    progress=read(prior/'stream_progress.json')
    done={p.stem for p in (prior/'done').glob('*.json')}
    scored={p.stem for p in (prior/'scored').glob('*.json')}
    print('PROGRESS',progress['stage'],len(done),len(scored),
          'active',len(progress['active']),'failed',len(progress['failed']),
          'freeze',(prior/'freeze.json').is_file(),'drain',(prior/'DRAIN').exists())
    for k in progress['failed']:
        rec=read(prior/'failure'/(k+'.json'))
        print('FAILED',k,rec['phase'],rec['error'][-420:])
    with (a.prior_code/'atlas/matrix.csv').open(encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    missing=[r['id'] for r in rows if r['id'] not in done]
    short=[r['id'] for r in rows if r['id'] in done and r['track']=='exposure' and
           read(prior/'done'/(r['id']+'.json'))['steps']<500]
    print('MISSING',len(missing),missing[:25],'EXPOSURE_BELOW_500',short)
    return progress


def migration(a):
    import fcntl
    from atlas import recover_stream as r, run, stream_run
    from atlas.episodes import TASKS
    require(run.HERE.parent.resolve()==a.code,'wrong imported code')
    old=a.prior
    require(not os.path.lexists(a.out),'new output required')
    with ExitStack() as locks:
        for p in (a.bridge/'worker.lock',a.bridge/'coordinator.lock',old/'coordinator.lock'):
            require(not p.is_symlink(),'unsafe lock path')
            f=locks.enter_context(p.open('rb'))
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        progress=inspect(a)
        require(progress['stage']=='fit' and not (old/'DRAIN').exists(),'requires settled fit')
        rows=run.manifest()
        done=r.check_progress(old,rows,progress)
        require(done==stream_run.restore(rows,old),'fit inventory mismatch')
        failed=set(progress['failed'])
        prior,expected,_=verify_src(a)
        require(expected==tree(a.code),'changed patch')
        require(sha(run.MATRIX)==prior['manifest'],'manifest mismatch')
        runtime=r.runtime(prior['runtime']['lanes_per_gpu'])
        base=dict(manifest=sha(run.MATRIX),smoke=0,runtime=runtime,code=prior['code'],
                  ids=[row['id'] for row in rows])
        require(prior==dict(base,deferred=[]) and progress['lanes_per_gpu']==runtime['lanes_per_gpu'],
                'prior runtime, concurrency or manifest mismatch')
        require(read(old/'imported.json')=={'ledger':None} and not (old/'imports.json').exists(),
                'nonempty shard history')
        hashes={task:stream_run.verify_one(a.root,task) for task in TASKS}
        require(read(old/'lock.json')==dict(base,inputs=hashes),'input audit')
        for task,h in hashes.items():
            require(r.path(old,task+'.pin').read_text()==h,'changed task '+task)
        byid={row['id']:row for row in rows}
        for k in failed:
            require(byid[k]['model']=='GlobalGaussian' and byid[k]['track']!='exposure'
                    and 'non-finite' in progress['failed'][k]
                    and 'norm' in progress['failed'][k], 'not a GG gradient failure '+k)
        groups={(byid[k]['track'],byid[k]['task']) for k in failed}
        redo={k for k,v in byid.items() if v['model']=='GlobalGaussian' and
              (a.all_gg or (v['track'],v['task']) in groups)}
        require(byid.keys()-done<=redo,'other fits missing')
        preserved=done-redo
        require(all(stream_run.dependencies(byid[k])<=preserved for k in preserved),
                'dependent row outside rerun scope')
        print('REFIT',len(redo),sum(int(byid[k]['cap_A800_min']) for k in redo),
              'slot minutes, retained',len(preserved),flush=True)
        new=dict(prior,code=expected)
        with tempfile.TemporaryDirectory(dir=a.out.parent,prefix='.gg-migrate-') as tmp:
            stage=Path(tmp)/'stage'
            stage.mkdir()
            for d in ('state','done','weights','scores','scored','failure'):
                (stage/d).mkdir()
            audit=r.carry(old,stage,rows,preserved)
            require(stream_run.restore(rows,stage)==preserved,'failed carry verification')
            for t,h in hashes.items():
                (stage/(t+'.pin')).write_text(h)
            r.write_json(stage/'stream_lock.json',new)
            r.write_json(stage/'lock.json',dict(base,inputs=hashes,code=expected))
            r.write_json(stage/'imported.json',{'ledger':None})
            src={name:sha(old/name) for name in ('stream_lock.json','lock.json',
                 'stream_progress.json','imported.json','events.jsonl','migration.json')
                 if (old/name).is_file()}
            failures={k:sha(old/'failure'/(k+'.json')) for k in failed}
            excluded={k:dict(receipt=sha(old/'done'/(k+'.json')),
                             weight=sha(old/'weights'/(k+'.pt'))) for k in done&redo}
            r.write_json(stage/'migration.json',dict(version=1,created=time.time(),
                 prior_lock=prior,new_lock=new,failed=failures,source_digests=src,
                 tool=sha(Path(__file__)),copied=audit,excluded=excluded,rerun=sorted(redo),
                 mode='whole-family' if a.all_gg else 'affected-panels',stage='fit',
                 transition=dict(changed=[KEY],before=prior['code'][KEY],after=expected[KEY],
                 purpose='GlobalGaussian norm overflow check and same-batch FP64 replay'),
                 inputs=hashes,scores_copied=0,optimizer_states_copied=0))
            require(not os.path.lexists(a.out),'concurrent publication')
            stage.rename(a.out)
    print('PUBLISHED',a.out,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['inspect','prepare','migrate'])
    for k,v in [('root','data'),('prior','run_stable'),('prior-code','src_stable'),
                ('out','run_gg'),('code','src_gg'),('bridge','dual')]:
        p.add_argument('--'+k,type=Path,default=Path(v))
    p.add_argument('--all-gg',action='store_true',help='repeat all GG training panels')
    a=p.parse_args()
    seen=[]
    for k in ('root','prior','prior_code','out','code','bridge'):
        path=getattr(a,k)
        require(not path.is_symlink(),'unsafe root')
        v=path.resolve()
        require(all(v!=q and v not in q.parents and q not in v.parents for q in seen),'overlap')
        seen.append(v)
        setattr(a,k,v)
    if a.action=='inspect':
        inspect(a)
    else:
        prepare(a)
        if a.action=='migrate':
            sys.path.insert(0,str(a.code))
            migration(a)


if __name__=='__main__':
    main()
