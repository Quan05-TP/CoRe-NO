"""Train-only, cross-fitted spectral and low-frequency image predictors.

Every BP reconstruction can be obtained with just the sparse image and
coefficients from the training split. The local frequency regression has a
separate complex multiplier per spatial window and frequency. Real folds
keep subjects intact. No test references are opened here.
"""
from pathlib import Path
import os,sys,math,time,json
import torch
import numpy as np
from torch.nn import functional as F
from stage import sha,put

TASKS=('sv','sm','rs','rm')

def get(home,task,split,field):
    assert field=='sparse' or (field=='dense' and split=='train')
    p=home/'cache'/task/split/(field+'.npy')
    meta=json.loads(p.with_suffix('.json').read_bytes())
    assert sha(p)==meta['sha256']
    a=np.load(p,mmap_mode='c')
    assert a.shape==tuple(meta['shape'])
    return torch.from_numpy(a)

def folds(home,task):
    src=json.loads((home/'cache'/task/'split.json').read_bytes())
    label=torch.tensor(src['train']['group' if task[0]=='r'else 'indices'])
    if task[0]=='r':
        assert len(label)==22416 and label.unique().numel()==8
    else:assert len(label)==14000
    fold=label%4
    assert (torch.bincount(fold)==len(label)//4).all()
    return fold

def windows(x):
    # Sine window at half hop. Reflection at the outer boundary.
    padded=F.pad(x[:,None],(32,)*4,mode='reflect')[:,0]
    chunks=padded.unfold(1,64,32).unfold(2,64,32)
    w=torch.sin((torch.arange(64,device=x.device)+.5)*(math.pi/64))
    temp=w[:,None]*w[None,:]
    return chunks,temp

def synth(z):
    # Overlap add and crop in the exact reverse lattice order.
    w=torch.sin((torch.arange(64,device=z.device)+.5)*(math.pi/64))
    u=z*(w[:,None]*w[None,:])
    x=F.fold(u.flatten(1,2).flatten(2).transpose(1,2),(320,320),64,stride=32)
    return x[:,0,32:-32,32:-32]

def spectrum(x,local):
    if local:
        x,w=windows(x)
        x=x*w
    return torch.fft.rfft2(x,norm='ortho')

def low(x):
    return F.avg_pool2d(x[:,None],16).flatten(1)
def add_stats(x,y,container):
    for local in (False,True):
        s=spectrum(x,local)
        t=spectrum(y,local)
        u=(s.conj()*t).sum(0,dtype=torch.complex128)
        k='tiles'if local else 'full'
        container[k]=container.get(k,0.)+u
        container[k+'auto']=container.get(k+'auto',0.)+s.abs().square().sum(0,dtype=torch.float64)
    a,b=low(x).double(),low(y).double()
    container['gram']=container.get('gram',0.)+a.T@a
    container['cross']=container.get('cross',0.)+a.T@b

def solve(stats):
    all_stats={k:sum(r[k]for r in stats)for k in stats[0]}
    result={}
    for k in ('full','tiles'):
        g=all_stats[k+'auto']
        q=all_stats[k]/(g+.0001*g.mean().clamp_min(.000001))
        result[k]=(q/q.abs().clamp_min(4.)*4.).to(torch.complex64)
    m=all_stats['gram']
    m.diagonal().add_(m.diag().mean()*.025)
    result['coarse']=torch.linalg.solve(m,all_stats['cross']).float()
    return result

def predict(model,x):
    global_est=torch.fft.irfft2(spectrum(x,False)*model['full'],norm='ortho')
    local=synth(torch.fft.irfft2(spectrum(x,True)*model['tiles'],norm='ortho'))
    lo=low(x)@model['coarse']
    lowpass=F.interpolate((lo-low(local)).reshape(-1,1,16,16),scale_factor=16,
                          mode='bilinear',align_corners=False)[:,0]
    return torch.stack((global_est,local,local+lowpass),1)

def fit(home,task,folder,bs=48):
    x,y=[get(home,task,'train',k)for k in ('sparse','dense')]
    assignments=folds(home,task)
    assert len(x)==len(y)==len(assignments)
    xx,w=windows(x[:5])
    assert (synth(xx*w)-x[:5]).abs().max()<.00001
    stats=[{}for _ in range(4)]
    t0=time.monotonic()
    for i in range(0,len(x),bs):
        xv,yv=x[i:i+bs],y[i:i+bs]
        idx=assignments[i:i+bs]
        for j in idx.unique().tolist():
            add_stats(xv[idx==j],yv[idx==j],stats[j])
        if (i//bs)%100==0:print('fit',task,i,round(time.monotonic()-t0,1),flush=True)
    out=[solve([s for k,s in enumerate(stats)if j!=k])for j in range(5)]
    tmp=folder/'estimators.tmp'
    torch.save(out,tmp)
    os.replace(tmp,folder/'estimators.pt')
    return x,assignments,out

def write(folder,split,x,labels,models,bs=48):
    p=folder/(split+'.npy')
    stamp=p.with_suffix('.json')
    cfg=sha(folder/'estimators.pt')
    if stamp.is_file():
        r=json.loads(stamp.read_bytes())
        assert sha(p)==r['sha256'] and cfg==r['coefficients']
        return
    shape=(len(x),3,256,256)
    out=np.lib.format.open_memmap(p.with_suffix('.part'),mode='w+',dtype='float16',shape=shape)
    start=time.monotonic()
    for i in range(0,len(x),bs):
        a=x[i:i+bs]
        g=labels[i:i+bs]
        y=a.new_empty(len(a),3,256,256)
        for j in g.unique().tolist():
            assert (j==4)==(split!='train')
            y[g==j]=predict(models[j],a[g==j])
        assert y.abs().max()<30.
        out[i:i+len(y)]=y.half().numpy()
        if (i//bs)%100==0:print('output',split,i,round(time.monotonic()-start,1),flush=True)
    out.flush()
    del out
    os.replace(p.with_suffix('.part'),p)
    put(stamp,dict(shape=list(shape),coefficients=cfg,wall=time.monotonic()-start,sha256=sha(p)))

def run(home,task,mode):
    start=time.monotonic()
    assert mode in ('development','blind') and task in TASKS
    torch.set_num_threads(6)
    folder=home/'linear524'/task
    folder.mkdir(parents=True,exist_ok=True)
    params=folder/'estimators.pt'
    if not params.exists():
        assert mode=='development'
        x,ids,coef=fit(home,task,folder)
    else:
        coef=torch.load(params,map_location='cpu',weights_only=True)
        if mode=='development':
            x=get(home,task,'train','sparse')
            ids=folds(home,task)
    if mode=='development':write(folder,'train',x,ids,coef)
    split='val' if mode=='development' else 'test'
    x=get(home,task,split,'sparse')
    write(folder,split,x,torch.full((len(x),),4),coef)
    end=folder/(mode+'.json')
    if end.exists():
        assert json.loads(end.read_bytes())['coefficients']==sha(params)
    else:put(end,dict(task=task,mode=mode,elapsed=time.monotonic()-start,coefficients=sha(params)))
    print('complete',task,mode,round(time.monotonic()-start,2),flush=True)

if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2],sys.argv[3])
