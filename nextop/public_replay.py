"""Fixed public test re-evaluation of development checkpoints.

The public objects have been used by previous studies. This is a secondary
evaluation, with labels withheld from all predictors. Use seal once, then run
the forecast action per task in parallel. Score only after all predictions
have been committed. Public coordinates have a separate sampling protocol.
"""
from __future__ import annotations
import argparse
import io
import os
from pathlib import Path
import tempfile
import time

import numpy as np
import torch
from . import holdout as h, runner, data, public_panel as panel
from .audit import require, sha
from .experts import EXPERTS

SEEDS = [13,29,47]
TASKS = ['HX','LDC','EL','PO','CY','AR']
CORE = ['Propagate','Kernel','DeepONet','FNO','CNO','GINO','MIMONet','TNP',
        'Transolver','LearnedCondensation','GlobalGaussian','Base','Response','Direct','InSample','Free',
        *runner.PREVIOUS]
EXTRA = {**{t:['ModeOnly','NoTrend','JointModes','Conditional',*runner.WEAK] for t in ('PO','EL')},
         **{t:['MeshDual','MeshLinear','NoMesh','Continuity','ContinuityPRESS'] for t in ('HX','LDC')},
         **{t:list(runner.FLOWS) for t in ('CY','AR')}}
EXTRA['HX'].append('NoFlux')


def seal(runs,sources,out):
    current=h._code()
    jobs,policies,panels,budget={},{},{},{}
    h._distinct(runs,'run directories')
    require(len(runs)==len(sources),'missing sources')
    for path,src in zip(runs,sources):
        root=Path(path).resolve(strict=True)
        source=h._package(src)
        complete,cd=h._json(root/'complete.json')
        policy,pd=h._json(root/'policy.json',complete['policy'])
        changes=h._verify_source(policy,source,current)
        require(policy['data_seed']==data.DATA_SEED and policy['split']=='val' and
                policy['seeds']==SEEDS and policy['save_weights'],'unpaired training')
        for k in ('batch','matched','seconds','max_steps','train_count','val_count'):
            require(budget.setdefault(k,policy[k])==policy[k],'different limits '+k)
        official=complete['receipts']
        require(set(official)=={f'{t}.{a}.{s}' for t in policy['tasks']
                for a in policy['arms'] for s in SEEDS},'incomplete training queue')
        for t in TASKS:
            if t not in policy['tasks']:
                continue
            meta,_=h._json(root/'panel'/(t+'.json'))
            require(panels.setdefault(t,meta)==meta,'unpaired task')
            for arm in policy['arms']:
                require(arm in CORE+EXTRA.get(t,[])+list(EXPERTS[t]),'undeclared arm')
                for s in SEEDS:
                    key=f'{t}.{arm}.{s}'
                    require(key not in jobs,'repeated model')
                    jobs[key]=h._job(root,key,policy,official[key],meta)
        policies[str(root)]=dict(complete=cd,policy=pd,source=str(source),changes=changes)
    require(set(jobs)=={f'{t}.{a}.{s}' for t in TASKS for s in SEEDS
                        for a in CORE+EXTRA.get(t,[])+list(EXPERTS[t])},'missing fits')
    return h._write(Path(out),dict(version=1,policies=policies,budget=budget,jobs=jobs,
                    experts={t:list(EXPERTS[t]) for t in TASKS},
                    tasks=TASKS,arms=CORE,extra=EXTRA,seeds=SEEDS,panels=panels,code=current))


def _open(seal,sha256):
    lock,_=h._json(Path(seal),sha256)
    require(lock['code']==h._code() and lock['tasks']==TASKS and lock['arms']==CORE and
            lock['experts']=={t:list(EXPERTS[t]) for t in TASKS} and
            lock['extra']==EXTRA and lock['seeds']==SEEDS,'source or plan changed')
    return lock


def _panel(root,t,meta,labels):
    root=Path(root)
    val=data._dense(Path(os.environ.get('NEXTOP_CENTER_ROOT') or root)/
                    data.CENTERS[t][0]/'val.npz',t,meta['val_count'],root) if t in data.CENTERS else (
                    data._atlas(root,t,'val',meta['val_count']))
    seen={v['group'] for v in val}
    train=data._atlas(root,t,'train',meta['train_count'],seen)
    require(all(meta[k]==v for k,v in {**data._summary('train',train),
            **data._summary('val',val)}.items()),'development data changed '+t)
    seen.update(v['group'] for v in train)
    query=(panel.labeled if labels else panel.public)(root,t,exclude=seen)
    require(len(query)==len({v['group'] for v in query}) and not
            seen.intersection(v['group'] for v in query),'non-independent test panel')
    return train,query


def _keys(lock,t):
    return {k:j for k,j in lock['jobs'].items() if j['task']==t}


@torch.no_grad()
def forecast(seal,sha256,root,out,task,device='cuda'):
    lock=_open(seal,sha256)
    folder=Path(out)/task
    require(not folder.exists() and task in TASKS,'fresh per-task path required')
    folder.parent.mkdir(exist_ok=True,parents=True)
    train,query=_panel(root,task,lock['panels'][task],False)
    stats=data.episodes.scales(train)
    ref=data._packed(train,stats,device)
    inputs=runner.visible(data._packed(query,stats,device))
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        stage=Path(tmp)/task
        stage.mkdir()
        records={}
        for key,job in _keys(lock,task).items():
            model=h._restore(key,job,{k:v.clone() for k,v in ref.items()})
            public={k:v.clone() for k,v in inputs.items()}
            runner.sync(public['x'])
            start=time.perf_counter()
            y=runner.predict(model,public,batch=8)
            runner.sync(y)
            cost=time.perf_counter()-start
            require(y.shape==(*inputs['q'].shape[:2],4),'bad shape')
            path=stage/(key+'.npy')
            np.save(path,y.cpu().numpy(),allow_pickle=False)
            records[key]=dict(inference=cost,prediction_sha256=sha(h._raw(path)))
            print(key,round(cost,4),flush=True)
            del model,y,public
        digest=h._write(stage/'predictions.json',dict(task=task,seal_sha256=sha256,
                    inputs=h._input_pin(query),records=records))
        require(not folder.exists() and _open(seal,sha256)==lock,'forecast collision')
        stage.rename(folder)
    return digest


def commit(seal,sha256,pred,out):
    lock=_open(seal,sha256)
    digests={}
    for t in TASKS:
        d=Path(pred)/t
        obj,digests[t]=h._json(d/'predictions.json')
        require(obj['task']==t and obj['seal_sha256']==sha256 and
                set(obj['records'])==set(_keys(lock,t)),'missing prediction')
        for key,item in obj['records'].items():
            require(sha(h._raw(d/(key+'.npy')))==item['prediction_sha256'],'bad prediction')
    return h._write(Path(out),dict(seal_sha256=sha256,tasks=digests))


def score(seal,sha256,root,pred,manifest,digest,out):
    lock=_open(seal,sha256)
    index,_=h._json(Path(manifest),digest)
    require(index['seal_sha256']==sha256 and set(index['tasks'])==set(TASKS),'incomplete predictions')
    for task in TASKS:
        d=Path(pred)/task
        obj,_=h._json(d/'predictions.json',index['tasks'][task])
        require(obj['task']==task and obj['seal_sha256']==sha256 and
                set(obj['records'])==set(_keys(lock,task)),'missing prediction')
        for key,item in obj['records'].items():
            require(sha(h._raw(d/(key+'.npy')))==item['prediction_sha256'],'bad prediction')
    out=Path(out)
    require(not out.exists(),'new output required')
    out.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage=Path(tmp)/'public'
        stage.mkdir()
        receipts={}
        for t in TASKS:
            folder=Path(pred)/t
            obj,_=h._json(folder/'predictions.json',index['tasks'][t])
            require(obj['task']==t and obj['seal_sha256']==sha256 and
                    set(obj['records'])==set(_keys(lock,t)),'different forecast set')
            train,query=_panel(root,t,lock['panels'][t],True)
            require(h._input_pin(query)==obj['inputs'],'different test inputs')
            target=data._packed(query,data.episodes.scales(train),'cpu')
            meta=dict(task=t,seal_sha256=sha256,train_sha256=lock['panels'][t]['train_sha256'],
                      sampling='one per group, full HX/LDC/CY, 256 area draws for EL/PO/AR',
                      **data._summary('test',query))
            for key,job in _keys(lock,t).items():
                path=folder/(key+'.npy')
                info=obj['records'][key]
                raw=h._raw(path)
                require(sha(raw)==info['prediction_sha256'],'prediction mismatch '+key)
                y=torch.from_numpy(np.load(io.BytesIO(raw),allow_pickle=False))
                errors=runner.score(y,target)
                record=dict(task=t,arm=job['arm'],seed=job['seed'],meta=meta,errors=errors,
                            sha256=job['sha256'],matched_errors=None,**job['training'],**info)
                receipt=stage/(key+'.json')
                h.audit.validate(record,receipt,'test')
                receipts[key]=h._write(receipt,record)
        h._write(stage/'complete.json',dict(seal_sha256=sha256,manifest_sha256=digest,
                tasks=TASKS,arms=CORE,seeds=SEEDS,extra=EXTRA,experts=lock['experts'],receipts=receipts))
        require(not out.exists(),'output collision')
        stage.rename(out)
    return len(receipts)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='action',required=True)
    for name in ('seal','forecast','commit','score'):
        cmd=sub.add_parser(name)
        cmd.add_argument('--out',required=True)
        if name=='seal':
            cmd.add_argument('--runs',nargs='+',required=True)
            cmd.add_argument('--sources',nargs='+',required=True)
        else:
            cmd.add_argument('--seal',required=True)
            cmd.add_argument('--sha256',required=True)
        if name=='forecast':
            cmd.add_argument('--task',choices=TASKS,required=True)
            cmd.add_argument('--device',default='cuda')
        if name in ('forecast','score'):
            cmd.add_argument('--root',required=True)
        if name in ('commit','score'):
            cmd.add_argument('--pred',required=True)
        if name=='score':
            cmd.add_argument('--manifest',required=True)
            cmd.add_argument('--digest',required=True)
    args=vars(p.parse_args())
    print(globals()[args.pop('action')](**args))


if __name__=='__main__':
    main()
