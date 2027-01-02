"""Resolve ambiguous channel counts in metadata using training samples only."""
import sys,json
from pathlib import Path
import numpy as np
import h5py
from stage import sha,TASK,put,splits,norm
from effects import publish

def rel(a,b):
    return float(np.sqrt(np.sum((a-b)**2,dtype=float)/np.sum(a*a,dtype=float)))
def audit(root):
    rows=[]
    for task, (name,kind,out) in TASK.items():
        d=root/'cache'/task
        info=json.loads((d/'split.json').read_bytes())
        checks=json.loads((d/'audit.json').read_bytes())
        assert all(not any(r['shared'])for r in checks.values())
        with h5py.File(root/'raw'/name,'r') as f:
            (ii,v,t),g,p=splits(f,task)
            assert ii.tolist()==info['train']['indices'] and t.tolist()==info['test']['indices']
            ids=ii[np.linspace(0,len(ii)-1,36).astype(int)]
            assert set(ids).isdisjoint(t) and len(set(ids))==36
            x,y=kind+',ss32_',kind+',ss64_'
            def values(k):return f[k][ids].astype('float32')
            raw=values(x+'raw')
            wide=values(y+'raw')
            a,b=values(x+'BP'),values(y+'BP')
            if task=='sm':
                with h5py.File(root/'raw'/TASK['sv'][0],'r')as h:
                    ref=h['ms_raw'][ids].astype('float32')
                    mapped=h['vc_BP'][ids].astype('float32')
                print('train sm BP reference cross-file',rel(values('vc_BP'),mapped),flush=True)
            else:ref=values(kind+'_raw')
            c=np.any(raw!=0,axis=1)
            e=np.any(wide!=0,axis=1)
            assert (c==c[:1]).all()and(e==e[:1]).all()
            r=dict(task=task,train_count=len(ids),active32=int(c[0].sum()),active64=int(e[0].sum()),
                active_matching_dense_error=rel(ref[:, :, c[0]],raw[:, :, c[0]]),
                raw32vs64=rel(raw,wide),bp32vs64=rel(a,b),normalized_bp32vs64=rel(norm(a),norm(b)),
                bp_equal_count=int((a==b).all(axis=(1,2)).sum()),raw_equal_count=int((raw==wide).all(axis=(1,2)).sum()))
            print('audit',r,flush=True)
            rows.append(r)
    for split in ('train','val'):
        for field in ('pressure','dense'):
            paths=[root/'cache'/task/split/(field+'.npy')for task in ('sv','sm')]
            hashes=[json.loads(p.with_suffix('.json').read_bytes())['sha256']for p in paths]
            print('cross',split,field,hashes[0]==hashes[1],flush=True)
            if field=='pressure':assert hashes[0]==hashes[1]
    a,b=[json.loads((root/'cache'/task/'split.json').read_bytes())for task in ('rs','rm')]
    assert a['subjects']==b['subjects']
    print('same ordered subject set',True,flush=True)
    publish(root/'cache'/'audit.csv',rows)
if __name__=='__main__':audit(Path(sys.argv[1]))
