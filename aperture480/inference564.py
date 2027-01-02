"""Start eligible blind predictions while other GPUs finish training.

Each device verifies its own inputs independently. The prediction set is
fixed by the design. Exports no targets. The final plan and commitment are
produced only after *every* fit and every prediction has passed validation.
"""
from pathlib import Path
import json,sys,time,os,subprocess
from collections import Counter
from stage import put,sha
from manifest559 import distribution,key,locked,extras,specification,config,check_older
from schedule554 import assign,check_record,read
from ledger529 import inspect
from challenge527 import CONDITIONS
from evidence551 import HELD,UHELD,source_for
from use552 import COMMON
from banks513 import setting
from blind529 import launch
from batched540 import run_pressure
import torch

SEALED='sealed564'
WAIT=8*3600
def await_files(paths,deadline,description):
    paths=list(paths)
    assert paths
    last=None
    while True:
        absent=[p for p in paths if not p.exists()]
        if not absent:return
        if len(absent)!=last:
            print('waiting',description,len(absent),absent[0],flush=True)
            last=len(absent)
        if time.monotonic()>=deadline:raise TimeoutError((description,len(absent),absent[0]))
        time.sleep(12)

def expected(home,slot):
    design=locked(home)
    table=distribution()
    items=design['bp']+design['pressure']+list(extras())
    own=[r for r in items if table[key(r)]==slot]
    own.sort(key=key)
    assert len(own)==27 and Counter(q['track']for q in own)=={'pressure':12,'bp':15}
    return own

def verify_training(home,r):
    if r['clock']=='legacy':v=check_older(home,r)
    else:v=check_record(config(home,r),assign(home,r))
    return specification(r,v)

def profile(home,slot,version):
    if version not in (HELD,UHELD):raise ValueError(version)
    assert version.isidentifier()
    p=home/version
    p.mkdir(exist_ok=True)
    import evidence551,pooled553
    f=evidence551 if version==HELD else pooled553
    logs=p/f'profile{slot}.log'
    if not (p/f'slot{slot}.json').exists():
        args=[sys.executable,'-Bu',str(Path(f.__file__)),str(p),str(slot),'blind']
        if version==HELD:args.append('orbit')
        with logs.open('ab')as out:
            subprocess.run(args,stdout=out,stderr=subprocess.STDOUT,check=True)
    rec=read(p/f'slot{slot}.json')
    assert rec['task']==('sv'if slot<4 else 'sm')and rec['levels']==['orbit']
    assert rec['slot']==slot and len(rec['rows'])==len(CONDITIONS)
    for entry,kind in zip(rec['rows'],CONDITIONS):
        r=entry['state']
        assert r['split']=='test' and r['kind']==kind and r['shard']==slot%4
        assert r['task']==rec['task'] and r['rows']==1250
        assert not set(r)&{'routes','gate','wave'}
        assert read(p/r['task']/kind/str(slot%4)/'done.json')==r
    print('prepared',slot,version,round(rec['seconds'],1),flush=True)

def execute(folder,slot):
    assert __debug__ and slot in range(8)
    assert folder.name==SEALED and len(os.environ['CUDA_VISIBLE_DEVICES'].split(','))==1
    home=folder.parent
    setting()
    t0=time.monotonic()
    deadline=t0+WAIT
    own=expected(home,slot)
    folder.mkdir(exist_ok=True)
    # Only own GPU can start transforms, after the corresponding training
    # lock has been released. Order independent of validation performance.
    for version in (HELD,UHELD):profile(home,slot,version)
    bp_rows=[r for r in own if r['track']=='bp']
    pp_rows=[r for r in own if r['track']=='pressure']
    task='sv'if slot<4 else 'sm'
    assert all(r['task']==task for r in pp_rows)
    specs={}
    # Most BP models are ready several hours before this slot is eligible.
    for r in bp_rows:
        await_files([config(home,r)],deadline,'bp')
        item=verify_training(home,r)
        launch(folder,item,'test')
        specs[key(r)]=item
    torch.cuda.empty_cache()
    remaining=list(pp_rows)
    group=range(4)if task=='sv'else range(4,8)
    while remaining:
        # One pass per group of available models. Missing banks never block
        # the unrelated methods. Old predictions are rehashed on restart.
        ready=[]
        for r in remaining:
            if not config(home,r).exists():continue
            if r['view']!=COMMON:
                source=source_for(r['view'],True)
                if not all((home/source/f'slot{i}.json').is_file()for i in group):continue
            ready.append(r)
        if not ready:
            if time.monotonic()>=deadline:raise TimeoutError([key(r)for r in remaining])
            time.sleep(15)
            continue
        items=[verify_training(home,r)for r in ready]
        print('pressure group',slot,len(items),len(remaining),flush=True)
        run_pressure(folder,items,task,'test')
        torch.cuda.empty_cache()
        for r,item in zip(ready,items):
            specs[key(r)]=item
            remaining.remove(r)
    summaries=[]
    for r in own:
        v=inspect(folder,specs[key(r)],rehash=True)
        summaries.append(v)
        print('verified',slot,v['token'],v['folder'],flush=True)
    put(folder/f'early{slot}.json',dict(slot=slot,items=summaries))
    print('all predictions checked',slot,len(summaries),round(time.monotonic()-t0,1),flush=True)

def seal(home,plan):
    from shard544 import combine
    from ledger529 import pieces
    assert __debug__
    root=home/SEALED
    h=sha(plan)
    jobs=read(plan)
    assert len(list(pieces(jobs)))==216
    for i in range(8):
        doc=read(root/f'early{i}.json')
        own=expected(home,i)
        assert doc['slot']==i and len(doc['items'])==len(own)
        specs=jobs['jobs'][str(i)]
        assert [key(s)for s in specs]==[key(r)for r in own]
        for spec,item in zip(specs,doc['items']):
            assert all(item[k]==v for k,v in spec.items())
        put(root/f'part{i}.json',dict(slot=i,plan=h,items=doc['items']))
    combine(root,plan)
    info=read(root/'commitment.json')
    assert info['count']==220 and info['total_files']==1900,info
    assert info['table']==sha(root/'commitment.csv') and info['plan']==h==sha(plan)
    print('sealed',info,flush=True)

if __name__=='__main__':
    if sys.argv[2]=='seal':
        home=Path(sys.argv[1])
        seal(home,home/'plan559.json')
    else:execute(Path(sys.argv[1]),int(sys.argv[2]))
