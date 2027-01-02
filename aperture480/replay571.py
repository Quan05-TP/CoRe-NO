"""Reproduce the locked OADAT experiment on one 8-GPU host or 2x4 hosts.

Run with --help. Uses the existing study implementations in fresh processes.
The train command stops at verified blind outputs. There is deliberately
no automatic reference release. No credentials or machine names are needed.
"""
import argparse,sys,os,time,subprocess,itertools,fcntl
import concurrent.futures as cf
from pathlib import Path

CODE=Path(__file__).resolve().parent
TASKS=('sv','sm','rs','rm')
TRACKS=('bp','pressure')
VIEWS=('candidate521','responses551','pooled553')
PHASES=('fetch','stage','linear','native','phase','basis','features','legacy','mirror','check',
        'train','seal','score','summarize','dry-run')
def command(module,*args):
    script=CODE/(module+'.py')
    if not script.is_file():raise FileNotFoundError(script)
    return [sys.executable,'-Bu',str(script),*map(str,args)]

def jobs(root,stage,slot):
    """Yield one child command and the durable receipt for a completed job."""
    s=str(slot)
    stamp=lambda d:root/d/f'slot{slot}.json'
    if stage=='phase':
        yield command('phase',root/'phase',s),root/'phase'/f'phase{slot}.npz'
    elif stage=='basis':
        yield command('banks513',root/'basis',s),stamp('basis')
    elif stage=='features':
        for mod,folder,mode in (('project521','candidate521','development'),
                                ('evidence551','responses551','development'),
                                ('pooled553','pooled553','development'),
                                ('project521','blind527','blind')):
            yield command(mod,root/folder,s,mode),stamp(folder)
    elif stage=='legacy':
        task=TASKS[slot%4]
        for dirname,a,b in (('bpfirst','deep','res'),('bpsecond','unet','naf')):
            name=a if slot<4 else b
            yield command('replay571',root,'_fit',s,dirname,name),root/dirname/f'{task}_{name}_relative_813729.json'
        method='paper' if slot<4 else 'rmse'
        yield command('omni516',root/'omni16',s,813729,1560),root/'omni16'/f'{task}_omni16_{method}_813729.json'
    elif stage=='train':
        for track in TRACKS:
            d=root/('confirm555_'+track)
            yield command('worker555',d,s,track),d/f'end{slot}.json'
        yield command('inference564',root/'sealed564',s),root/'sealed564'/f'early{slot}.json'
    elif stage=='score':
        yield command('score533',root/'scores570',s,root/'sealed564',root/'plan559.json'),stamp('scores570')
    else:raise ValueError(stage)

def legacy(root,slot,folder,method):
    assert 0<=slot<8
    assert (folder,method) in [('bpfirst','deep'),('bpfirst','res'),('bpsecond','naf'),('bpsecond','unet')]
    from imagefit import run
    run(root/folder,TASKS[slot%4],method,slot,813729,seconds=1560,recipe='relative')

def launch(args,command,log,device=None,cwd=None):
    env=dict(os.environ)
    env.update(CUDA_VISIBLE_DEVICES=''if device is None else str(device),OMP_NUM_THREADS='1',
               MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONUNBUFFERED='1')
    if device is None:env['OMP_NUM_THREADS']='4'
    log=args.root/'replay571'/(str(log)+'.log')
    with log.open('ab')as stream:
        stream.write((time.strftime('%Y-%m-%d %H:%M:%S UTC ',time.gmtime())+repr(command)+'\n').encode())
        stream.flush()
        print('start',log.name,'gpu',device,flush=True)
        subprocess.run(command,env=env,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,
                       cwd=cwd,check=True)
        print('complete',log.name,flush=True)

def pending(args,slot,device):
    d=args.root/'replay571'
    with (d/f'slot{slot}.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for j,(cmd,stamp)in enumerate(jobs(args.root,args.phase,slot)):
            # The actual training and inference scripts validate existing
            # records on restart. Preprocessing records have elapsed fields
            # which must not be recomputed after completion.
            if stamp.is_file() and args.phase in ('phase','basis','features'):
                print('existing',stamp,flush=True)
                continue
            stamp.parent.mkdir(exist_ok=True,parents=True)
            launch(args,cmd,f'{args.phase}_{slot}_{j}',device)
            assert stamp.is_file(),stamp

def mapping(slot_ids,device_ids):
    slots=tuple(map(int,slot_ids.split(',')))
    devices=device_ids.split(',')
    assert len(slots)==len(devices)>0
    assert len(slots)==len(set(slots))==len(set(devices))
    assert all(0<=s<8 for s in slots)and all(d and d.strip()==d for d in devices)
    return list(zip(slots,devices))

def test(root):
    assert __debug__
    assert mapping('4,5,6,7','0,1,2,3')==[(i+4,str(i))for i in range(4)]
    for name in ('phase','basis','features','legacy','train','score'):
        manifest=[(v,p) for s in range(8)for v,p in jobs(root,name,s)]
        assert len(manifest)==len(set(p for v,p in manifest))
        assert all(p.is_relative_to(root) and Path(v[2]).is_relative_to(CODE)for v,p in manifest)
        if name=='train':
            assert len(manifest)==24 and all(v[2].endswith(('worker555.py','inference564.py'))for v,p in manifest)
            assert not any('target' in Path(v[2]).name for v,p in manifest)
        if name=='legacy':assert len(manifest)==24
        print(name,len(manifest),'unique completion paths',flush=True)
    from manifest559 import extras
    expected={root/r['folder']/(r['token']+'.json')for r in extras()}
    assert expected=={p for s in range(8)for _,p in jobs(root,'legacy',s)}
    assert all(expected.isdisjoint({p for _,p in jobs(root,'train',s)})for s in range(8))
    print('schedule dry run passed',flush=True)

def serial(a):
    r,t=a.root,a.phase
    invoke=lambda label,mod,*p:launch(a,command(mod,*p),str(t)+'_'+str(label))
    todo=a.tasks.split(',')
    assert set(todo)<=set(TASKS)
    if t=='fetch':
        from stage import TASK
        invoke('raw','fetch',r/'raw',*[TASK[k][0] for k in todo],'--workers',a.workers)
        for method in ['oadat','omni']:invoke(method,'sources',r/'upstream',method)
    elif t=='stage':
        for k in todo:
            invoke(k,'stage',k,'--raw',r/'raw','--cache',r/'cache','--workers',a.workers)
            if k[0]=='s':launch(a,command('preview',k,2304),'preview_'+k,cwd=r)
    elif t=='linear':
        for k,mode in itertools.product(todo,('development','blind')):
            invoke(k+'_'+mode,'contexts524',r,k,mode)
    elif t=='native':
        for k in todo:invoke(k,'native',k,'--root',r)
    elif t=='mirror':
        invoke(a.node,'space558',r,*[k+'/'+v for k in TASKS[:2]for v in VIEWS])
    elif t=='check':
        for mod in ('verify556','verify564','verify565'):invoke(a.node+'_'+mod,mod,r)
    elif t=='seal':
        invoke('inventory','manifest559',r,'full')
        invoke('seal','inference564',r,'seal')
        for f in (r/'plan559.json',r/'clocks559.csv',r/'sealed564'/'commitment.csv',r/'sealed564'/'commitment.json'):
            from stage import sha
            print(sha(f),f,flush=True)
    elif t=='summarize':
        invoke('metrics','statistics565',r/'scores570',r/'sealed564',r/'plan559.json')
        for track in TRACKS:invoke(track,'panel570',r,track,'final')
    else:raise ValueError(t)

def main():
    assert __debug__,'Do not use python -O'
    if len(sys.argv)==6 and sys.argv[2]=='_fit':
        legacy(Path(sys.argv[1]),int(sys.argv[3]),sys.argv[4],sys.argv[5])
        return
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path,help='shared study storage, separate from the code tree')
    p.add_argument('phase',choices=PHASES)
    p.add_argument('--slots',default='0,1,2,3,4,5,6,7',help='global slot indices on this host')
    p.add_argument('--devices',default=None,help='visible CUDA IDs in slot order, inherited by default')
    p.add_argument('--tasks',default=','.join(TASKS))
    p.add_argument('--workers',default=6,type=int,choices=range(1,11))
    p.add_argument('--node',default='0',choices=('0','1'),help='per-host log suffix for mirror and check')
    a=p.parse_args()
    r=a.root=a.root.resolve()
    if a.phase=='dry-run':return test(r)
    assert not r.is_relative_to(CODE)and not CODE.is_relative_to(r)
    (r/'replay571').mkdir(exist_ok=True,parents=True)
    if a.phase in ('phase','basis','features','legacy','train','score'):
        ids=a.devices if a.devices is not None else os.environ.get('CUDA_VISIBLE_DEVICES',a.slots)
        pairs=mapping(a.slots,ids)
        if a.phase=='train':
            from manifest559 import locked
            locked(r)
        if a.phase=='score':
            assert (r/'sealed564'/'references'/'verified.json').is_file()
        with cf.ThreadPoolExecutor(len(pairs))as pool:
            pending_jobs=[pool.submit(pending,a,s,d)for s,d in pairs]
            for f in cf.as_completed(pending_jobs):f.result()
    else:serial(a)
if __name__=='__main__':main()
