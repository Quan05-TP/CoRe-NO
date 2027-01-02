"""Verify complete validation archives. Create compact public tables on the cluster."""
import numpy as np
from pathlib import Path
import json,sys
from compare522 import pressure
from profiles512 import REGIMES
from effects import publish
from stage import sha

def grouping(home,arc=False):
    rows=[]
    folders=('arc1','arc2','arc3') if arc else ('bpgroup1','bpgroup2')
    seed,steps=(380021,18500) if arc else (358147,21000)
    for folder in folders:
        for p in sorted((home/folder).glob('*.json')):
            r=json.loads(p.read_bytes())
            task,arm=r['task'],r['arm']
            assert r['weights']==sha(p.with_suffix('.pt')) and r['outputs']==sha(p.with_suffix('.npz'))
            assert r['seed']==seed and r['steps']==steps and r['batch']==16
            assert r['width']==64 and r['depth']==3 and r['coef']==.005
            cache=home/'cache'/task
            c=home/'linear524'/task
            assert r['candidates']==[json.loads((c/(s+'.json')).read_bytes())['sha256']for s in ('train','val')]
            assert r['source']==[json.loads((cache/s/(k+'.json')).read_bytes())['sha256']
                                 for s in ('train','val')for k in ('sparse','dense')]
            path=cache/'val'/'dense.npy'
            assert sha(path)==r['source'][-1]
            y=np.load(path,mmap_mode='r')
            with np.load(p.with_suffix('.npz'))as f:
                x=f['pred']
                n=1000 if task[0]=='s' else 2802
                assert x.shape==y.shape==(n,256,256)
                z=[]
                for i in range(0,n,64):
                    e=x[i:i+64].astype(np.float64)-y[i:i+64]
                    z.append(np.stack([np.sqrt((e*e).mean((1,2))),np.abs(e).mean((1,2))],1))
                a=np.concatenate(z)
                assert np.isfinite(a).all()and np.allclose(f['rmse'],a[:,0],rtol=1.e-5)
                err,mae=a.mean(0)
                assert abs(err-r['rmse'])<.000001 and abs(mae-r['mae'])<.000001
            keys=('task','arm','seed','steps','train','setup','parameters','inference','weights')
            entry={k:r[k]for k in keys}
            entry.update(rmse=float(err),mae=float(mae))
            print('trial',task,arm,round(float(err),7),round(float(mae),7),round(r['train'],2),flush=True)
            rows.append(entry)
    assert len(rows)==len({(a['task'],a['arm'])for a in rows})==8*len(folders)
    assert all({a['task']for a in rows if a['arm']==r['arm']}=={'sv','sm','rs','rm'}for r in rows)
    publish(home/folders[-1]/'all.csv',rows)

def waves(home):
    rows=[]
    for task in ['sv','sm']:
        for kind in ['expanded',*REGIMES]:
            summaries=[]
            for i in range(4):
                folder=home/'candidate521'/task/kind/str(i)
                rec=json.loads((folder/'done.json').read_bytes())
                assert rec['kind']==kind and rec['shard']==i
                assert rec['split']==('train' if kind=='expanded'else 'val')
                assert sha(folder/'record.npz')==rec['hashes']['record.npz']
                with np.load(folder/'record.npz')as f:
                    stat=f['aux']
                    assert stat.shape==(rec['rows'],13)
                    summaries.append((rec['wave'],stat[:,10].astype(float).mean(),rec['compute']))
            a,b,c=zip(*summaries)
            raw,timing,transfer,automatic=np.mean(a,axis=0)
            rows.append(dict(task=task,kind=kind,initial=raw,timing=timing,filter=transfer,auto=automatic,
                        gate=float(np.mean(b)),seconds=float(np.sum(c))))
    publish(home/'candidate521'/'wave.csv',rows)
    print('verified',len(rows),'wave conditions',flush=True)

def clocks(home):
    for f in ['linear524','basis','candidate521','blind527','wide530']:
        if f=='linear524':
            for t in ('sv','sm','rs','rm'):
                v={name:json.loads((home/f/t/(name+'.json')).read_bytes())for name in ('development','blind')}
                print('clocks',f,t,v['development']['elapsed'],v['blind']['elapsed'])
            continue
        for i in (0,4):
            arr=[json.loads((home/f/f'slot{j}.json').read_bytes())for j in range(i,i+4)]
            key='elapsed' if f=='wide530'else 'seconds'
            print(f,arr[0]['task'],round(sum(x[key]for x in arr),2),round(max(x[key]for x in arr),2))
def main(home,name):
    if name=='waves':waves(home)
    elif name=='group':grouping(home)
    elif name=='arc':grouping(home,True)
    elif name=='steer':pressure(home,['steer1','steer2'],'steer2/all.csv',16,698453)
    elif name=='feed':pressure(home,['feed1','feed2'],'feed2/all.csv',16,494217)
    elif name=='wide':pressure(home,['widefit531'],'widefit531/all.csv',8,519703)
    elif name=='decisions':pressure(home,['dec1','dec2','benefit1','benefit2'],'dec2/all.csv',32,241789)
    elif name=='clocks':clocks(home)
    else:raise ValueError(name)
if __name__=='__main__':
    for name in sys.argv[2:]:main(Path(sys.argv[1]),name)
