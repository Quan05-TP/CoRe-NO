"""CPU checks on compute nodes. Do not reuse CPU stress draws for scoring."""
import time,json,sys
from pathlib import Path
import numpy as np
import torch
from stage import put,sha
from distortion520 import features,train,build
from profiles512 import disparity,sample,SALT
from spectral import spec
from reliability import transform

def data(home,task,split):
    assert split in ('train','val')
    d=home/'cache'/task/split
    path=d/'signal.npy'
    assert json.loads(path.with_suffix('.json').read_bytes())['sha256']==sha(path)
    x=np.load(path,mmap_mode='c')
    return torch.cat([spec(torch.from_numpy(x[j:j+192]),320).contiguous()for j in range(0,len(x),192)])

def run(root,task):
    torch.set_num_threads(7)
    t=time.monotonic()
    src=data(root.parent,task,'train')
    obs=data(root.parent,task,'val')
    assert (len(src),len(obs))==(14000,1000)
    print('source',task,len(src),round(time.monotonic()-t,1),flush=True)
    m=src[:80]
    u=transform(m,torch.randn(80,32)*16.,torch.randn(80,32)*.2)
    residual=(features(m)-features(u)).abs()
    print('feature',float(residual.max()),float(residual.mean()),flush=True)
    assert residual.mean()<.00002
    net=train(src)
    print('fit',time.monotonic()-t,flush=True)
    with torch.no_grad():
        stats=[]
        for mode in ('clean','echo','random'):
            idx=torch.arange(len(obs))
            if mode=='random':arr=torch.cat([h for y,h,w in build(obs,88309)])*obs
            else:arr=sample(obs,idx,mode,SALT['val'])
            entry={'initial':float(disparity(arr,obs).mean())}
            for adj in ('soft','hard','risk','all'):
                y,p,g=net.correction(arr,adj)
                entry[adj]=float(disparity(y,obs).mean())
            entry.update(q=[float(u)for u in p.quantile(p.new_tensor([.1,.5,.9,.99]))],
                        mean=float(p.mean()),confidence=float(g.mean()),setting=mode)
            stats.append(entry)
            print('diagnostic',task,mode,entry,flush=True)
    put(root/(task+'.json'),dict(task=task,wall=time.monotonic()-t,statistics=stats))
    print('complete',task,flush=True)

if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2])
