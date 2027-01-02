"""Run one deterministic queue on an assigned device, one process per fit.

Arguments to each subprocess fix the plan row. No evaluation reference access.
On failure keep the exact log and continue the independent fits. An unverified
or missing fit blocks the complete prediction commitment.
"""
from pathlib import Path
import sys,json,os,subprocess,time,traceback
from schedule554 import SEEDS,CLOCKS,BP,PRESSURE,TASKS,build,order,assign,check_record,read,fixture
from stage import sha,put

def batch(home,track):
    return [assign(home,r)for r in build(track)]

def directory(home,track):
    return home/('confirm555_'+track)

def study(home,track,slot):
    return [r for r in order(build(track),slot)]

def train(home,r):
    root=home/r['folder']
    root.mkdir(exist_ok=True)
    slot=r['slot']
    task=r['task']
    seed=r['seed']
    cap=r['allocated']
    steps=r['updates']
    name=r['method']
    print('assignment',r,flush=True)
    if r['track']=='bp':
        if name in ('deep','unet'):
            from imagefit import run
            run(root,task,name,slot,seed,seconds=cap,steps=steps,recipe='relative',charge_setup=bool(cap))
        else:
            from bp525 import execute
            from arcs543 import factory
            assert name in ('global','stack')
            execute(root,slot,task,r['arm'],seed,steps,cap,factory=factory,charge_setup=bool(cap))
    elif r['track']=='pressure':
        from use552 import fit
        idx=(4 if task=='sm'else 0)+slot%4
        fit(root,idx,r['view'],r['arm'],seed,steps,cap,charge_setup=bool(cap))
    else:raise ValueError(r)
    rec=check_record(root/(r['token']+'.json'),r)
    print('validated',r['token'],rec['steps'],round(rec['train'],2),flush=True)

def invoke(home,track,slot,k):
    u=study(home,track,slot)
    assert 0<=k<len(u)
    r=assign(home,u[k])
    cfg=directory(home,track)/f'job{slot}_{k:02d}.json'
    assert read(cfg)==r
    train(home,r)

def run(home,track,slot):
    assert __debug__ and slot in range(8)
    assert track in ('pressure','bp')
    assert len(os.environ['CUDA_VISIBLE_DEVICES'].split(','))==1
    root=directory(home,track)
    root.mkdir(exist_ok=True)
    t0=time.monotonic()
    errors=[]
    completed=[]
    for k,u in enumerate(study(home,track,slot)):
        log=root/f'job{slot}_{k:02d}.log'
        try:
            r=assign(home,u)
            put(log.with_suffix('.json'),r)
            path=home/r['folder']/(r['token']+'.json')
            if not path.is_file():
                print('start',slot,k,r['task'],r['method'],r['clock'],r['seed'],flush=True)
                with log.open('ab')as fd:
                    args=[sys.executable,'-Bu',str(Path(__file__)),'fit',str(home),str(slot),track,str(k)]
                    p=subprocess.run(args,stdin=subprocess.DEVNULL,stdout=fd,stderr=subprocess.STDOUT)
                if p.returncode:raise RuntimeError((p.returncode,log.name))
            rec=check_record(path,r)
            completed.append(dict(k=k,digest=sha(path),setup=sha(log.with_suffix('.json'))))
            print('fitted',slot,k,r['task'],r['method'],r['clock'],rec['steps'],round(time.monotonic()-t0,1),flush=True)
        except Exception as err:
            errors.append(k)
            print('failed',slot,k,repr(err),flush=True)
            traceback.print_exc()
    if errors:raise RuntimeError(errors)
    put(root/f'end{slot}.json',dict(slot=slot,track=track,items=completed))
    print('queue complete',slot,track,len(completed),round(time.monotonic()-t0,1),flush=True)

def inspect(home,track):
    done=0
    root=directory(home,track)
    for slot in range(8):
        n=0
        for k,u in enumerate(study(home,track,slot)):
            p=home/u['folder']/(u['token']+'.json')
            if p.exists():
                done+=1
                n+=1
        print('progress',track,slot,n,flush=True)
    print('complete fits',track,done,len(build(track)),flush=True)

def preflight(home):
    from verify552 import verify
    from batched540 import bind
    from types import SimpleNamespace
    import torch
    fixture()
    verify()
    v=torch.randn(8,64*320)
    x=SimpleNamespace(normfactor=torch.rand(1,v.size(1))+.001)
    assert torch.equal(bind(None,None,v,'rawnet',x),(v/x.normfactor).clamp(-15.,15.))
    for track in ('bp','pressure'):
        times=[]
        for i in range(8):
            total=0.
            for entry in study(home,track,i):
                # A scheduling estimate from previous development runs. It has
                # no effect on accuracy selection or caps.
                r=dict(entry)
                if track=='bp' or r['view']=='candidate521':r=assign(home,r)
                if track=='bp':cost={'global':660,'stack':660,'deep':630,'unet':1960}[r['method']]
                else:cost={'modl':720,'lag':1150,'network':410,'combined':1150}.get(r['method'],920)
                total+=r.get('allocated',r['cap']-260)+95 if r['cap'] else cost+150
            times.append(round(total))
        print('estimated',track,times,flush=True)
    print('complete confirmation preflight',flush=True)

if __name__=='__main__':
    assert __debug__
    mode,home=sys.argv[1],Path(sys.argv[2])
    if mode=='fit':invoke(home,sys.argv[4],int(sys.argv[3]),int(sys.argv[5]))
    elif mode=='start':run(home,sys.argv[4],int(sys.argv[3]))
    elif mode=='status':inspect(home,sys.argv[3])
    elif mode=='test':preflight(home)
    else:raise ValueError(mode)
