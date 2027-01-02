"""Inventory of expected predictions. No reference is opened by this script."""
from pathlib import Path
import hashlib,os,sys,json
import numpy as np
from stage import sha,put
from effects import publish
from challenge527 import CONDITIONS

def stable(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def pieces(plan):
    assert set(plan['jobs'])==set(str(k)for k in range(8))
    seen=set()
    for slot,arr in plan['jobs'].items():
        for v in arr:
            assert set(v)=={'track','folder','token','weights'}
            assert v['track']in ('pressure','bp')
            for k in ('folder','token'):
                assert Path(v[k]).name==v[k]and v[k] not in ('','.','..')
            label=tuple(v[k]for k in ('track','folder','token'))
            assert label not in seen
            seen.add(label)
            yield v
    assert len(seen)>0

def check_files(folder,expect,n,prefix=''):
    result={}
    assert {p.stem for p in folder.glob(prefix+'*.npy')}==set(expect)
    for k in expect:
        p=folder/(k+'.npy')
        a=np.load(p,mmap_mode='r',allow_pickle=False)
        assert a.dtype==np.float32
        assert a.shape==((n,1024)if k.endswith('_risk')else (n,256,256))
        result[p.name]=sha(p)
    return result

def native(home,task):
    dest=home/'native'/task
    meta=dest/'test.json'
    rec=json.loads(meta.read_bytes())
    p=dest/'test.npy'
    ref=json.loads((home/'cache'/task/'test'/'sparse.json').read_bytes())
    assert rec['task']==task and rec['split']=='test' and rec['inputs']==ref['sha256']
    assert rec['shape']==ref['shape'] and rec['sha256']==sha(p)
    assert rec['source']=='200b7e905456d642c54d4fac48602b3166cc727a'
    return dict(track='bp',task=task,folder='native',token=task+'_native',weights=stable(rec['weights']),
        training=rec['source'],meta=sha(meta),predictions=stable({'test.npy':rec['sha256']}),
        files=1,records=ref['shape'][0])

def inspect(root,spec,rehash=True):
    home=root.parent
    task=spec['token'].split('_')[0]
    track=spec['track']
    p=root/track/spec['folder']/spec['token']
    done=p/'done.json'
    rec=json.loads(done.read_bytes())
    assert rec['split']=='test' and rec['spec']==spec
    cfg=home/spec['folder']/(spec['token']+'.json')
    assert sha(cfg)==rec['training_record']
    r=json.loads(cfg.read_bytes())
    assert r['task']==task and r['weights']==spec['weights']==sha(cfg.with_suffix('.pt'))
    obs='signal' if track=='pressure' else 'sparse'
    base=home/'cache'/task
    inp=json.loads((base/'test'/(obs+'.json')).read_bytes())
    assert rec['inputs']['observed']==inp['sha256'] and rec['inputs']['split']==sha(base/'split.json')
    n=inp['shape'][0]
    assert n==rec['inputs']['n']==(5000 if task[0]=='s'else 14010)
    if track=='pressure':
        assert task in ('sv','sm')
        expected=[k+'_'+s for k in CONDITIONS for s in ('pred','risk')]
        for kind in CONDITIONS:
            f=home/'blind527'/task/kind
            assert rec['transforms'][kind]==[sha(f/str(j)/'done.json')for j in range(4)]
    else:
        expected=['bp_pred'] if 'method'in r else ['bp_pred','bp_risk']
    assert sorted(rec['predictions'])==sorted(k+'.npy'for k in expected)
    if rehash:assert check_files(p,expected,n)==rec['predictions']
    return dict(track=track,task=task,folder=spec['folder'],token=spec['token'],weights=spec['weights'],
        training=sha(cfg),meta=sha(done),predictions=stable(rec['predictions']),files=len(expected),records=n)

def inventory(root,plan_path,rehash=True):
    plan=json.loads(plan_path.read_bytes())
    assert plan['release']=='OADAT' and plan['split']=='test'
    records=[]
    for s in pieces(plan):
        r=inspect(root,s,rehash)
        records.append(r)
        print('checked',r['folder'],r['token'],r['files'],r['records'],flush=True)
    for task in ('sv','sm','rs','rm'):records.append(native(root.parent,task))
    records.sort(key=lambda r:(r['track'],r['task'],r['folder'],r['token']))
    return records

def commit(root,manifest):
    rows=inventory(root,manifest)
    table=root/'commitment.csv'
    publish(table,rows)
    put(root/'commitment.json',dict(release='OADAT',split='test',table=sha(table),plan=sha(manifest),
                                    count=len(rows),total_files=sum(r['files']for r in rows)))
    print('commitment',sha(table),sha(manifest),len(rows),flush=True)
if __name__=='__main__':commit(Path(sys.argv[1]),Path(sys.argv[2]))
