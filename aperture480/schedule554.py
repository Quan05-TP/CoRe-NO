"""One-shot eight-slot design, independent weights and paired records.

A slot is a physical device, not a desired random seed or a data split.
No GPU runs two experiments at once. Use the same frozen specification
on all devices and record the slot separately from a legacy array selector.
"""
from pathlib import Path
import json,sys,math
from stage import put,sha
from evidence551 import BANK,UNION,UVIEW,PRIMARY,source_for
from use552 import COMMON,VIEWS
from contexts524 import TASKS
from profiles512 import REGIMES
from challenge527 import EXTRA

SEEDS=(690011,763219,821647)
CLOCKS=('updates','time')
BP=('global','stack','deep','unet')
# Differences within an information budget include preprocessing, never
# access to a different trace. Neural baselines below are retrained versions.
PRESSURE={
    'original':(COMMON,'full-lpd'),
    'pooled':(UVIEW,'full-lpd'),
    'separate':(PRIMARY,'full-lpd'),
    'corrected':(COMMON,'full-corrected'),
    'network':(COMMON,'rawnet'),
    'modl':(COMMON,'modl'),
    'lag':(COMMON,'lag'),
    'combined':(PRIMARY,'lag')
}
STEPS={'pressure':11000,'bp':21000}
CAP={'pressure':1550,'bp':1590}
PROTOCOL='paired554'

def read(p):return json.loads(p.read_bytes())

def token(task,arm,seed,track):
    if track=='bp' and arm in ('deep','unet'):return f'{task}_{arm}_relative_{seed}'
    return f'{task}_{arm}_{seed}'

def designs(track,labels):
    tasks=TASKS if track=='bp' else TASKS[:2]
    assert len(labels)%2==0
    for i,clock in enumerate(CLOCKS):
        for s,seed in enumerate(SEEDS):
            # Stagger by device and host. The two observations of a
            # simulation remain paired even when trained on different hosts.
            for a,name in enumerate(labels):
                view,arm=PRESSURE[name]if track=='pressure' else ('linear524'if name in ('stack','global')else 'raw',name)
                for u,task in enumerate(tasks):
                    cfg=f'{PROTOCOL}_{track}_{clock}_{name.replace("-","_")}'
                    slot=(a+2*s+i)%4+4*((a//4+s+i+u)%2)
                    yield dict(track=track,method=name,view=view,arm=arm,task=task,clock=clock,
                         folder=cfg,token=token(task,arm,seed,track),seed=seed,slot=slot,
                         updates=STEPS[track]if clock=='updates'else 0,
                         cap=CAP[track]if clock=='time'else 0)

def balance(schedule):
    # Separate long, short and setup-limited BP fits evenly. The device
    # assignment is generated before training, independently of any result.
    from itertools import groupby
    assert schedule
    result=[]
    for _,items in groupby(schedule,key=lambda r:(r['clock'],r['seed'])):
        block=list(items)
        for j,r in enumerate(block):
            s=SEEDS.index(r['seed'])
            i=CLOCKS.index(r['clock'])
            if r['track']=='bp':
                a=BP.index(r['method'])
                u=TASKS.index(r['task'])
                # Each method uses two slots on each host per seed and all
                # four GPU indices. Four deep U-Net fits rotate across hosts.
                r['slot']=(u+s+i+2*(a//2))%4+4*((a+s+i+u//2)%2)
            result.append(r)
    return result

def build(track,labels=None):
    assert track in ('pressure','bp')
    labels=labels or (tuple(PRESSURE)if track=='pressure'else BP)
    rows=balance(list(designs(track,labels)))
    assert len(rows)==len({(r['folder'],r['token'])for r in rows})
    assert len(rows)==len(labels)*len(CLOCKS)*len(SEEDS)*(2 if track=='pressure'else 4)
    for r in rows:
        assert (bool(r['cap'])^bool(r['updates']))and 0<=r['slot']<8
    for clock in CLOCKS:
        for seed in SEEDS:
            block=[r for r in rows if r['clock']==clock and r['seed']==seed]
            counts=[sum(r['slot']==slot for r in block)for slot in range(8)]
            assert max(counts)-min(counts)<=1,counts
    for method in labels:
        for task in (TASKS[:2]if track=='pressure'else TASKS):
            group=[r for r in rows if r['task']==task and r['method']==method]
            assert {r['slot']//4 for r in group}=={0,1}
            assert {r['slot']%4 for r in group}==set(range(4))
    return rows

def order(rows,slot):
    own=[r for r in rows if r['slot']==slot]
    def priority(r):
        k=SEEDS.index(r['seed'])
        i=CLOCKS.index(r['clock'])
        if r['track']=='bp':
            a=BP.index(r['method'])
            return ((k*2+i),((a+slot+k)%4))
        a=list(PRESSURE).index(r['method'])
        return ((k*2+i),((a+slot+3*k)%len(PRESSURE)))
    return sorted(own,key=priority)

def overhead(home,r):
    # Add every worker's recorded time for the extra development bank
    # including extra controls, validation, transfer and duplicate fits.
    # Charge the entire recorded amount once across the three time replicates,
    # with no credit for any reuse by a second model or the step comparison.
    if r['track']=='bp':
        if r['view']=='raw':return 0.
        return float(read(home/'linear524'/r['task']/'development.json')['elapsed'])
    if r['view']==COMMON:return 0.
    folder=home/source_for(r['view'],False)
    begin=0 if r['task']=='sv' else 4
    records=[read(folder/f'slot{i}.json')for i in range(begin,begin+4)]
    assert all(a['task']==r['task']for a in records)
    return sum(float(a['seconds'])for a in records)

def common_overhead(home,task):
    begin=0 if task=='sv'else 4
    return sum(float(read(home/d/f'slot{i}.json')['seconds'])
               for d in ('basis',COMMON)for i in range(begin,begin+4))

def assign(home,r):
    cost=overhead(home,r)
    shared=common_overhead(home,r['task']) if r['track']=='pressure'else 0.
    credit=math.ceil(shared/len(SEEDS)) if r['method']=='network'and r['cap'] else 0
    debit=math.ceil(cost/len(SEEDS)) if r['cap']else 0
    assert r['cap']==0 or r['cap']-debit>=300,(r,cost)
    return dict(r,extra_total=cost,shared_total=shared,credit=credit,debit=debit,
                allocated=r['cap']+credit-debit)

def check_record(p,r):
    s=read(p)
    assert s['task']==r['task'] and s['seed']==r['seed'] and s['batch']==16
    assert s.get('method',s.get('arm'))==r['arm']
    assert s['weights']==sha(p.with_suffix('.pt'))and s['outputs']==sha(p.with_suffix('.npz'))
    assert s['seconds']==r['allocated']and s['limit']==r['updates']
    if r['track']=='pressure':
        assert s['bank']==r['view'] and (s['width'],s['depth'])==(40,2)
        assert s['slot']==r['slot']%4+(4 if r['task']=='sm' else 0)
    else:
        assert s['slot']==r['slot']
    setup=s.get('setup',s.get('setup_including_wait'))
    if r['clock']=='time':
        assert s['charge_setup']
        assert abs(setup+s['fit_limit']-s['seconds'])<.002
        assert s['train']+.02>=s['fit_limit'] and s['train']<s['fit_limit']+8.
        assert setup+s['train']+r['debit']-r['credit']<=r['cap']+8.
    else:
        assert not s['charge_setup']and s['steps']==r['updates']
    return s

def fixture():
    for name in ('pressure','bp'):
        rows=build(name)
        print(name,len(rows),[len(order(rows,i)) for i in range(8)])
        for m in set(r['method']for r in rows):
            n=[sum(r['slot']==i and r['method']==m for r in rows)for i in range(8)]
            assert min(n)>=1,(m,n)
        assert sum(len(order(rows,i))for i in range(8))==len(rows)
    print('device, seed, clock and output uniqueness checks passed',flush=True)

if __name__=='__main__':fixture()
