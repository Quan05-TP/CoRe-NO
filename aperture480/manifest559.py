"""Validate the exact development-locked fits and assign blind inference jobs.

No held-out labels or per-record target arrays are read here. Once issued, a
plan cannot be silently replaced. BP jobs are separable from pressure jobs.
"""
from pathlib import Path
from collections import Counter
import json,sys,math,time
from stage import put,sha
from effects import publish
from ledger529 import pieces
from schedule554 import build,order,assign,check_record,SEEDS,CLOCKS,BP,PRESSURE,TASKS,read
from challenge527 import CONDITIONS

DESIGN='f9ce518712fc731f80606303b61cb0cc405285577e5f8d678dd8f1b4abd7ed9e'
REVISION='9015d8d0bc93570f36b2171172b4fa2dc287e6f4'
TRACKS=('bp','pressure')
ARCHIVES=(('bpfirst','deep','relative'),('bpfirst','res','relative'),
          ('bpsecond','naf','relative'),('bpsecond','unet','relative'),
          ('omni16','omni16','paper'),('omni16','omni16','rmse'))

def locked(home):
    p=home/'paired554_design.json'
    assert sha(p)==DESIGN
    data=read(p)
    assert data==dict(bp=build('bp'),pressure=build('pressure'),seeds=list(SEEDS),clocks=list(CLOCKS))
    return data

def extras():
    for task in TASKS:
        for folder,model,recipe in ARCHIVES:
            yield dict(track='bp',task=task,method=model,arm=model,recipe=recipe,seed=813729,
                view='raw',clock='legacy',folder=folder,token=f'{task}_{model}_{recipe}_813729')

def key(r):return (r['track'],r['folder'],r['token'])
def config(home,r):return home/r['folder']/(r['token']+'.json')

def check_older(home,r):
    p=config(home,r)
    v=read(p)
    assert v['weights']==sha(p.with_suffix('.pt'))and v['outputs']==sha(p.with_suffix('.npz'))
    assert v['task']==r['task']and v['seed']==r['seed']and v['method']==r['method']and v['recipe']==r['recipe']
    assert v['seconds']==1560 and v['batch']==16
    return v

def new_specs(home,track,design,complete=True):
    queue=home/('confirm555_'+track)
    specs=[]
    for slot in range(8):
        rows=order(design[track],slot)
        assert len(rows)==12
        evidence=[]
        for i,u in enumerate(rows):
            path=config(home,u)
            if not complete and not path.exists():continue
            lock=queue/f'job{slot}_{i:02d}.json'
            r=assign(home,u)
            assert read(lock)==r
            v=check_record(path,r)
            assert v['steps']>0 and v['train']>0 and v['parameters']>0
            assert len(v['weights'])==64 and v['seed']==r['seed']
            evidence.append(dict(k=i,digest=sha(path),setup=sha(lock)))
            specs.append((r,v))
        if complete:
            end=queue/f'end{slot}.json'
            assert len(evidence)==12 and read(end)==dict(track=track,slot=slot,items=evidence)
    assert len(set(key(r)for r,v in specs))==len(specs)
    return specs

def distribution():
    # For each array give all GPUs one method from each compute stratum,
    # three seeds and two clocks apportioned as evenly as possible. Keep
    # the shared pressure transforms on the array's home node.
    result={}
    def putrow(r,slot):
        k=key(r)
        assert slot in range(8)and k not in result
        result[k]=slot
    for r in build('pressure'):
        base=('sv','sm').index(r['task'])*4
        pair=(('combined','lag'),('pooled','separate'),('corrected','original'),('network','modl'))
        h,j=next((i,g.index(r['method']))for i,g in enumerate(pair)if r['method']in g)
        offset=SEEDS.index(r['seed'])+3*CLOCKS.index(r['clock'])
        putrow(r,base+((2*offset+j+h)%4))
    # Split 30 fits per BP task into eight equal 15-job queues with
    # alternating heavy and light tasks and one OmniNet context per GPU.
    entries=build('bp')+list(extras())
    for k,task in enumerate(('sv','rs','sm','rm')):
        arr=[r for r in entries if r['task']==task]
        assert len(arr)==30
        legacy=[r for r in arr if r['method']=='omni16']
        rest=[r for r in arr if r['method']!='omni16']
        for j,r in enumerate(legacy):putrow(r,2*k+j)
        # The two arrays of a given modality have complementary remainders.
        for j,r in enumerate(rest):putrow(r,(j+2*k)%8)
    assert len(result)==216
    for i in range(8):
        own=[k for k,s in result.items()if s==i]
        assert Counter(a for a,b,c in own)=={'pressure':12,'bp':15}
        assert sum(b=='omni16'for a,b,c in own)==1
        assert sum(c.startswith('r')for a,b,c in own)in (7,8)
        assert all(c.startswith('sv'if i<4 else 'sm')for a,b,c in own if a=='pressure')
    return result

def specification(r,v):
    return {**{k:r[k]for k in ('track','folder','token')},'weights':v['weights']}

def plan(specs):
    assignment=distribution()
    jobs={str(i):[]for i in range(8)}
    for r,v in sorted(specs,key=lambda item:key(item[0])):
        jobs[str(assignment[key(r)])].append(specification(r,v))
    out=dict(release='OADAT',split='test',protocol_commit=REVISION,design=DESIGN,jobs=jobs,
             primary='separate',extension='combined',conditions=list(CONDITIONS),seeds=list(SEEDS),
             clocks=list(CLOCKS),native='four BP checkpoints verified independently')
    assert len(list(pieces(out)))==len(specs)
    return out

def charged(r,v):
    setup=v.get('setup',v.get('setup_including_wait'))
    assert math.isfinite(setup)and setup>=0
    extra=r['extra_total']/len(SEEDS)
    common=r['shared_total']/len(SEEDS)if r['method']!='network' else 0.
    return dict(**r,train_seconds=v['train'],setup_seconds=setup,updates_done=v['steps'],
                allocated_seconds=v['seconds'],charge_without_rounding=setup+v['train']+extra+common,
                parameters=v['parameters'],weight_sha256=v['weights'],validation_sha256=v['outputs'])

def write(home,tracks):
    data=locked(home)
    legacy=[(r,check_older(home,r))for r in extras()]
    specs=[]
    for track in tracks:specs+=new_specs(home,track,data)
    assert len(specs)==96*len(tracks)
    out=plan(specs+legacy)
    assert len({v['weights']for r,v in specs+legacy})==len(specs)+len(legacy)
    if len(tracks)==1:
        assert tuple(tracks)==('bp',)
        p=home/'bp559.json'
    else:
        assert tuple(tracks)==TRACKS
        p=home/'plan559.json'
        if (home/'bp559.json').exists():
            prior=read(home/'bp559.json')
            for slot,items in prior['jobs'].items():
                assert items==[v for v in out['jobs'][slot]if v['track']=='bp']
    table=home/('clocks559.csv'if len(tracks)==2 else 'clocks_bp559.csv')
    publish(table,[charged(r,v) for r,v in sorted(specs,key=lambda x:key(x[0]))])
    put(p,out)
    print('validation complete',len(specs),len(legacy),sha(p),sha(table),flush=True)

def fixture(home):
    d=locked(home)
    cfg=distribution()
    fake=plan([(s,{'weights':'1'*64}) for s in d['pressure']+d['bp']+list(extras())])
    for i in range(8):
        jobs=fake['jobs'][str(i)]
        assert len(jobs)==27
        print('slot',i,len(jobs),Counter(j['token'].split('_')[0] for j in jobs if j['track']=='bp'),flush=True)
    assert all(key(v)in cfg for v in pieces(fake))
    for r in extras():check_older(home,r)
    print('assignment and 24 legacy fits verified',flush=True)

if __name__=='__main__':
    assert __debug__
    home=Path(sys.argv[1])
    mode=sys.argv[2]
    if mode=='test':fixture(home)
    elif mode=='bp':write(home,('bp',))
    elif mode=='full':write(home,TRACKS)
    else:raise ValueError(mode)
