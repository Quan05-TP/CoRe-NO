"""CPU validation of a phase-invariant shape test and source-only routing."""
from pathlib import Path
import sys,time,json
import numpy as np
import torch
from banks513 import NF,REGIMES,sha,put
from profiles512 import SALT,sample
from guard517 import Shape,feature,spectrum
from spectral import spec

def source(home,task,split):
    d=home/'cache'/task/split
    assert split in ('train','val')
    assert sha(d/'signal.npy')==json.loads((d/'signal.json').read_bytes())['sha256']
    a=torch.from_numpy(np.load(d/'signal.npy',mmap_mode='c'))
    out=torch.empty(len(a),32,NF,dtype=torch.complex64)
    for i in range(0,len(a),512):
        q=a[i:i+512]
        out[i:i+len(q)]=spec(q,NF)
    return out

def main(home,task,root):
    torch.set_num_threads(4)
    st=time.monotonic()
    ref=source(home,task,'train')
    clean=source(home,task,'val')
    print('source',task,len(ref),len(clean),time.monotonic()-st,flush=True)
    shape=Shape(ref[:10000])
    refscore=shape.value(ref[10000:])
    quantile=torch.tensor([.50,.90,.95,.99,.995,.999])
    q=refscore.quantile(quantile)
    print('reference',q.tolist(),flush=True)
    stats={}
    index=torch.arange(len(clean))
    for name in REGIMES:
        v=sample(clean,index,name,SALT['val'])
        score=shape.value(v)
        adj,strength=shape.filter(v)
        rmse=lambda a:float(((a-clean).flatten(1).norm(dim=1)/clean.flatten(1).norm(dim=1)).mean())
        record=dict(q=score.quantile(quantile).tolist(),fraction=(score[:,None]>q).float().mean(0).tolist(),
                    q50=score.median().item(),original=rmse(v),filtered=rmse(adj))
        print(name,record['q50'],record['fraction'][3:],record['original'],record['filtered'],flush=True)
        stats[name]=record
    put(root/(task+'.json'),dict(task=task,ref=q.tolist(),rows=stats))
    print('done',task,time.monotonic()-st,flush=True)

if __name__=='__main__':main(Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3]))
