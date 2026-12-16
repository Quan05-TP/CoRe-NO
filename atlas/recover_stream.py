"""Wait for a failed Atlas stream, migrate verified fits and run the remainder.

Launch from a separate, immutable deployment with the QPE numerical fix.
Use the old and new approved SHA-256 values for atlas/qpe.py.

python -u -m atlas.recover_stream --root DATA --prior OLD_OUT --prior-code OLD_SRC \
    --out NEW_OUT --qpe-before OLD_SHA256 --qpe-after NEW_SHA256

The old coordinator must already have created coordinator.lock. This process
blocks on that lock until all original workers exit. An unsuccessful migration
never publishes a partial NEW_OUT. A no-failure exit creates no new run.
Resume an already published output with atlas.stream_run, no deferrals and
the lane count recorded in NEW_OUT/stream_lock.json.

Add --drained-restart-qpe to transfer a deliberately drained fit queue.
Keep the prior DRAIN file in place. All QPE rows and ablations are restarted
under the new solver; verified baseline fits are retained. Pending data can
finish compiling independently before the new coordinator freezes the run.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import time

from . import merge, run, stream_run


def require(condition, detail):
    if not condition:
        raise ValueError('stream recovery: '+str(detail))


def path(root, rel):
    return merge._path(root, rel)


def record(root, rel):
    return merge._json(path(root, rel))


def write_json(dest, data):
    with dest.open('x', encoding='utf8') as f:
        json.dump(data, f, allow_nan=False, sort_keys=True, indent=2)


def inventory(src):
    tree = {}
    for package in ('atlas', 'zero423'):
        base = merge._path(src, package, directory=True)
        for p in base.rglob('*.py'):
            key = p.relative_to(src).as_posix()
            tree[key] = run.digest(path(src, key))
    return tree


def transition(old, new, before, after):
    key = 'atlas/qpe.py'
    require(all(merge.SHA.fullmatch(s) for s in (before, after)) and before!=after,
            'two distinct approved QPE digests required')
    require(old.get(key)==before and new.get(key)==after, 'wrong QPE digest')
    changed = {name for name in old if old[name]!=new.get(name)}
    added = sorted(new.keys()-old.keys())
    require(changed=={key}, 'other prior sources changed or removed')
    require(all(name=='atlas/recover_stream.py' or
                re.fullmatch(r'atlas/test_[A-Za-z0-9_]+\.py', name) for name in added),
            'unapproved source addition')
    return dict(changed=sorted(changed), added=added, before=before, after=after,
                purpose='QPE nonfinite FP64 fallback')


def runtime(lanes):
    import torch
    require(type(lanes) is int and 1<=lanes<=8, 'bad lane count')
    require(torch.cuda.device_count()==4, 'need four devices')
    gpu = [torch.cuda.get_device_name(i) for i in range(4)]
    require(all('A800' in name for name in gpu), 'need four A800s')
    return dict(gpu=gpu, torch=str(torch.__version__), cuda=torch.version.cuda,
                lanes_per_gpu=lanes)


def verify_locks(args, rows, tasks, drained=None):
    old = args.prior
    stamp = record(old,'stream_lock.json')
    code = inventory(args.prior_code)
    replacement = inventory(run.HERE.parent)
    require(code==stamp['code'], 'prior source digest changed')
    change = transition(code,replacement,args.qpe_before,args.qpe_after)
    manifest = run.digest(run.MATRIX)
    require(run.digest(path(args.prior_code,'atlas/matrix.csv'))==manifest, 'old matrix')
    lanes = stamp['runtime']['lanes_per_gpu']
    common = dict(manifest=manifest, smoke=0, runtime=runtime(lanes), code=code,
                  ids=[r['id'] for r in rows])
    deferred = stamp['deferred']
    require(isinstance(deferred,list) and deferred==sorted(set(deferred))
            and set(deferred)<=set(tasks), 'unknown prior deferrals')
    require(stamp==dict(common,deferred=deferred), 'stream lock mismatch')
    require(not os.path.lexists(old/'imports.json'), 'foreign shard ledger')
    if deferred or os.path.lexists(old/'import_request.json'):
        require(stream_run.read(path(old,'import_request.json'))==[], 'shard imports unsupported')
    committed = os.path.lexists(old/'imported.json')
    if drained is None or committed:
        require(record(old,'imported.json')=={'ledger':None}, 'prior imports not committed empty')
    if drained is not None:
        expected_defer = [] if committed else deferred
        require(drained['deferred']==expected_defer, 'deferred tasks changed')
        require(not os.path.lexists(old/'lock.json') or committed,
                'partial import transaction')
        change['purpose'] = 'Restart all QPE and ablation rows with FP64 analytic solves'
    hashes = {}
    for task in tasks:
        if drained is not None and not os.path.lexists(old/(task+'.pin')):
            continue
        h = stream_run.verify_one(args.root,task)
        require(path(old,task+'.pin').read_text()==h, 'input pin '+task)
        hashes[task] = h
    if drained is not None:
        require({p.stem for p in old.glob('*.pin')}==hashes.keys(), 'unknown input pin')
        require(drained['pending_inputs']==sorted(set(tasks)-hashes.keys()), 'pending input mismatch')
        require(not committed or len(hashes)==len(tasks), 'missing committed inputs')
    if drained is None or committed:
        require(record(old,'lock.json')==dict(common,inputs=hashes), 'prior lock mismatch')
    fresh = dict(common,code=replacement,deferred=[])
    return stamp, fresh, hashes, change


def checked_ids(old, directory, suffix, allowed):
    base = merge._path(old,directory,directory=True)
    found = set()
    for p in base.iterdir():
        require(p.suffix==suffix and p.stem in allowed, 'foreign artifact '+p.name)
        path(old,directory+'/'+p.name)
        found.add(p.stem)
    return found


def check_progress(old, rows, progress, drained=False):
    phase = progress.get('stage')
    require(phase in ('fit','score'), 'unknown phase')
    if drained:
        require(phase=='fit' and progress['active']=={} and progress['draining'] is True
                and not progress['input_errors'] and not progress['import_error']
                and os.path.lexists(old/'DRAIN'), 'source not drained')
        path(old,'DRAIN')
    else:
        require(not progress['active'] and not progress['draining'] and not progress['deferred']
                and not progress['pending_inputs'] and not progress['input_errors']
                and not progress['import_error'], 'source not settled')
    all_ids = {r['id'] for r in rows}
    final_ids = {r['id'] for r in rows if r['stage']=='fit'}
    done = checked_ids(old,'done','.json',all_ids)
    scored = checked_ids(old,'scored','.json',final_ids)
    failed = progress['failed']
    permitted, completed = (all_ids, done) if phase=='fit' else (final_ids, scored)
    require(isinstance(failed,dict) and failed and failed.keys()<=permitted-completed,
            'unknown or already successful failure')
    require(progress['total']==len(permitted) and progress['count']==len(completed)
            and progress['remaining']==len(permitted-completed), 'progress count')
    failure_ids = checked_ids(old,'failure','.json',all_ids)
    require(failed.keys()<=failure_ids, 'missing failure detail')
    for key, error in failed.items():
        rec = record(old,'failure/'+key+'.json')
        require(rec['id']==key and rec['phase']==phase and rec['error']==error, 'failure detail '+key)
    weights = checked_ids(old,'weights','.pt',all_ids)
    require(done<=weights, 'missing weight')
    if phase=='score':
        require(done==all_ids and scored|failed.keys()==final_ids, 'incomplete scoring inventory')
        require(scored==stream_run.restore(rows,old,score=True), 'inconsistent scores')
        path(old,'freeze.json')
    else:
        require(not scored and not os.path.lexists(old/'freeze.json'), 'scores or freeze in fit phase')
    files = checked_ids(old,'scores','.csv',final_ids)
    require(scored<=files and (phase=='score' or not files), 'unexpected score output')
    return done


def copy_verified(origin, target, rel, expected):
    src, dst = path(origin,rel), target/rel
    require(not dst.exists(), 'duplicate file '+rel)
    shutil.copyfile(src,dst)
    require(run.digest(dst)==expected, 'file digest '+rel)


def carry(old, stage, rows, done):
    records, audit = {}, {}
    for r in rows:
        key = r['id']
        if key not in done:
            continue
        receipt = 'done/'+key+'.json'
        weight = 'weights/'+key+'.pt'
        receipt_hash = run.digest(path(old,receipt))
        copy_verified(old,stage,receipt,receipt_hash)
        d = record(stage,receipt)
        merge._row(d,r,records)
        skipped = d.get('skipped_batches',[])
        require(isinstance(skipped,list) and len(skipped)<=3 and skipped==sorted(set(skipped))
                and all(type(i) is int and 0<=i<d['steps'] for i in skipped)
                and d.get('updates',d['steps'])==d['steps']-len(skipped), 'update counters '+key)
        copy_verified(old,stage,weight,d['sha256'])
        item = dict(receipt=receipt_hash,weight=d['sha256'],milestones={})
        if r['track']=='exposure':
            require(500<=d['steps']<=5000 and not skipped, 'invalid exposure '+key)
            schema = merge._schema(stage/weight)
            for step in range(500,d['steps']+1,500):
                rel = 'state/'+key+'.'+str(step)+'.pt'
                h = run.digest(path(old,rel))
                copy_verified(old,stage,rel,h)
                require(merge._schema(stage/rel)==schema, 'wrong milestone structure '+rel)
                item['milestones'][str(step)] = h
        records[key], audit[key] = d, item
    require(records.keys()==done, 'foreign completed rows')
    return audit


def stage_run(args, stage, rows, tasks, progress):
    old = args.prior
    drained = getattr(args,'drained_restart_qpe',False)
    done = check_progress(old,rows,progress,drained)
    prior, fresh, hashes, change = verify_locks(args,rows,tasks,progress if drained else None)
    require(progress['lanes_per_gpu']==(1 if progress['stage']=='score'
            else prior['runtime']['lanes_per_gpu']), 'concurrency conflict')
    for d in ('state','done','weights','scores','scored','failure'):
        (stage/d).mkdir()
    extra = {}
    if drained:
        from .episodes import domains
        excluded = {}
        for row in rows:
            key = row['id']
            if key not in done and key not in progress['failed']:
                continue
            require(row['task'] not in progress['deferred'] and set(domains(row))<=hashes.keys(),
                    'dispatched without verified data '+key)
            require(stream_run.dependencies(row)<=done, 'unsettled dependency '+key)
            if key in done and (row['model']=='QPE' or row['track']=='ablate'):
                receipt = 'done/'+key+'.json'
                item = record(old,receipt)
                require(item.get('key')==key and item.get('smoke') is False,
                        'wrong excluded receipt '+key)
                h = run.digest(path(old,'weights/'+key+'.pt'))
                require(item['sha256']==h, 'changed excluded weight '+key)
                excluded[key] = dict(receipt=run.digest(path(old,receipt)),weight=h,
                                     reason='restart entire QPE family under one solver')
        done -= excluded.keys()
        extra = dict(mode='drained-restart-qpe',excluded=excluded,
                     pending_inputs=progress['pending_inputs'],prior_deferred=progress['deferred'])
    audit = carry(old,stage,rows,done)
    if progress['stage']=='score':
        # Regenerate from the copied files to validate the previous global
        # freeze, then deliberately discard it. The new runner re-freezes.
        run.freeze(rows,stage)
        require(record(stage,'freeze.json')==record(old,'freeze.json'), 'wrong prior freeze')
        (stage/'freeze.json').unlink()
    for task,h in hashes.items():
        (stage/(task+'.pin')).write_text(h)
    write_json(stage/'stream_lock.json',fresh)
    if len(hashes)==len(tasks):
        write_json(stage/'lock.json',dict({k:v for k,v in fresh.items() if k!='deferred'},inputs=hashes))
        write_json(stage/'imported.json',{'ledger':None})
    require(stream_run.restore(rows,stage)==done,'bad migration')
    provenance = ['stream_lock.json','lock.json','stream_progress.json','imported.json']
    if drained:
        provenance += ['DRAIN','import_request.json']+[t+'.pin' for t in hashes]
        provenance = [name for name in provenance if os.path.lexists(old/name)]
    if progress['stage']=='score':
        provenance.append('freeze.json')
    source = {f:run.digest(path(old,f)) for f in provenance}
    failures = {k:run.digest(path(old,'failure/'+k+'.json')) for k in progress['failed']}
    write_json(stage/'migration.json',dict(version=1,created=time.time(),prior_lock=prior,
               new_lock=fresh,source_digests=source,transition=change,inputs=hashes,
               failed=failures,stage=progress['stage'],copied=audit,scores_copied=0,
               optimizer_states_copied=0,**extra))
    return fresh['runtime']['lanes_per_gpu']


def recover(args):
    import fcntl
    from .episodes import TASKS
    old, out = args.prior, args.out
    for other in (old,args.root,args.prior_code,run.HERE.parent):
        require(out!=other and out not in other.parents and other not in out.parents,
                'overlapping output paths')
    require(not os.path.lexists(out), 'new output already exists')
    print('Waiting for prior coordinator and workers to release their lock',flush=True)
    with path(old,'coordinator.lock').open('rb') as prior_guard:
        fcntl.flock(prior_guard,fcntl.LOCK_EX)
        progress = record(old,'stream_progress.json')
        if progress['failed']=={}:
            print('No current failures. Nothing migrated or launched.',flush=True)
            return 0
        require(not os.path.lexists(out), 'new output already exists')
        rows = run.manifest()
        out.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='.atlas-recovery-',dir=out.parent) as tmp:
            stage = Path(tmp)
            lanes = stage_run(args,stage,rows,TASKS,progress)
            with (stage/'coordinator.lock').open('x+b') as guard:
                fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
                require(not os.path.lexists(out),'new output exists at publication')
                stage.rename(out)
                print('Verified and published',out,'lanes per GPU',lanes,flush=True)
                args.lanes_per_gpu, args.defer = lanes, []
                return stream_run.launch(args,guard)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root','prior','prior-code','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--qpe-before',required=True)
    parser.add_argument('--qpe-after',required=True)
    parser.add_argument('--drained-restart-qpe',action='store_true',
                        help='require a drained fit queue and re-fit all QPE and ablation rows')
    parser.add_argument('--poll-seconds',type=float,default=10)
    parser.add_argument('--idle-minutes',type=float,default=1440)
    args = parser.parse_args()
    for name in ('root','prior','prior_code','out'):
        setattr(args,name,getattr(args,name).resolve())
    if args.poll_seconds<=0 or args.idle_minutes<0:
        parser.error('invalid polling interval or idle timeout')
    for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
        os.environ[k] = '1'
    return recover(args)


if __name__=='__main__':
    sys.exit(main())
