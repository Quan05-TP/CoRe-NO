"""Compact training/estimation report for the two devices' shared filesystem."""
import sys,time,statistics,math
from collections import Counter,defaultdict
from pathlib import Path
from manifest559 import locked,config
from schedule554 import order,assign,read

def elapsed(path):
    if not path.is_file():return 0.,0
    text=path.read_bytes()[-2048:].decode(errors='replace')
    for line in reversed(text.splitlines()):
        z=line.split()
        if len(z)<4 or z[0]!='step':continue
        k=1 if z[1].isdigit()else 2
        try:return float(z[k+1]),int(z[k])
        except ValueError:continue
    return 0.,0

def speed(r):
    return {'global':.032,'stack':.028,'unet':.094,'deep':.028,
            'original':.076,'corrected':.078,'modl':.060,'network':.030,
            'pooled':.076,'separate':.076,'lag':.095,'combined':.095}[r['method']]

def progress(home):
    d=locked(home)
    per_slot=defaultdict(list)
    stats=defaultdict(list)
    failed=[]
    for track in ('bp','pressure'):
        basedir=home/('confirm555_'+track)
        total=0
        for slot in range(8):
            queue=order(d[track],slot)
            path=basedir/f'worker{slot}.log'
            text=path.read_text(errors='replace') if path.exists()else ''
            failed.extend((slot,v)for v in text.splitlines()if v.startswith('failed '))
            for k,u in enumerate(queue):
                r=assign(home,u)
                f=config(home,r)
                log=basedir/f'job{slot}_{k:02d}.log'
                arrived=f.exists()
                if arrived:
                    v=read(f)
                    total+=1
                    assert v['task']==u['task']and v['seed']==u['seed']and v['steps']>0
                    setup=v.get('setup',v.get('setup_including_wait'))
                    train=v['train']
                    extra=log.stat().st_mtime-log.with_suffix('.json').stat().st_mtime-setup-train
                    stats[r['method']].append((train/v['steps'],setup,max(0.,extra)))
                per_slot[slot].append((r,arrived,log))
        print('count',track,total,96,'clean exits',len(list(basedir.glob('end*.json'))),'errors',len(failed),flush=True)
    for failure in failed:print('ERROR',*failure,flush=True)
    remainder=[]
    for slot,queue in sorted(per_slot.items()):
        now='done'
        done=0
        sec={'bp':0.,'pressure':0.}
        for r,arrived,p in queue:
            if arrived:
                done+=1
                continue
            track=r['track']
            active,step=elapsed(p)
            if not step and p.exists():active=max(0.,time.time()-p.stat().st_mtime)
            observed=stats[r['method']]
            if observed:
                dt,setup,extra=[statistics.median(k)for k in zip(*observed)]
                extra=min(extra,250.)
            else:
                dt=speed(r)
                setup=95. if track=='pressure'else 65.
                extra=75. if track=='pressure' else (42. if r['method']=='unet' else 21.)
            if now=='done':
                now=f"{track}/{r['method']}/{r['clock']}/{r['seed']}@{step}"
            if step>1000:dt=active/step
            if r['updates']:
                secs=(0. if step else setup)+dt*max(0.,r['updates']-step)
            else:
                secs=max(0.,r['allocated']-active-(setup if step else 0.))
            sec[track]+=secs+extra
        rem=sum(sec.values())
        remainder.append(rem)
        print('slot',slot,done,now,'min',*[round(sec[k]/60)for k in ('bp','pressure')],flush=True)
    print('fit projection hours',round(min(remainder)/3600.,2),round(max(remainder)/3600.,2),
          'pending scoring',flush=True)
    for m,a in sorted(stats.items()):
        print('rates',m,len(a),*[round(statistics.median(k),4)for k in zip(*a)],flush=True)

if __name__=='__main__':
    progress(Path(sys.argv[1]))
