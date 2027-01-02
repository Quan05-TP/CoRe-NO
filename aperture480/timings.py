"""Timing and initial optimization smoke tests. Only the original training prefix."""
from pathlib import Path
import time,sys,math,traceback
import numpy as np
import torch
from restoration import Image,context
from rangefit import run as geometry
from stage import put
from sources import check

MODELS=("res","unet","omni","naf","geom","band","deep","fast")

def tick():
    torch.cuda.synchronize()
    return time.monotonic()

def one(name,x,y,root,task,slot,seed=737):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(seed)
    net=Image(name).cuda().to(memory_format=torch.channels_last)
    nn=sum(t.numel()for t in net.parameters())
    lr=.0003 if name in ('omni','unet')else .0006
    opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.0001,foreach=True)
    batch=8 if name=='omni' else 16
    print('starting',task,name,slot,batch,nn,flush=True)
    gen=torch.Generator(device=x.device).manual_seed(seed)
    t=tick()
    n=len(x)-256
    for j in range(1,2001):
        ids=torch.randint(n,(batch,),device=x.device,generator=gen)
        ctx=context(x[:n],y[:n],ids,seed,n) if name=='omni' else None
        inp=x[ids,None]
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            pred=net(inp,ctx)
        loss=(pred-y[ids,None]).square().mean()
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.param_groups[0]['lr']=lr*min(1.,.1+j/60.)
        opt.step()
        if j%20==0 or j==1:
            elapsed=tick()-t
            assert torch.isfinite(loss) and torch.isfinite(norm)
            if j==1 or j%200==0:print('timing',name,j,round(elapsed,3),round(float(loss.sqrt()),6))
            if elapsed>100.:break
    net.eval()
    err=[]
    with torch.no_grad():
        for k in range(n,len(x),batch):
            ids=torch.arange(k,min(k+batch,len(x)),device=x.device)
            ctx=context(x[:n],y[:n],ids,seed,n,False) if name=='omni' else None
            with torch.autocast('cuda',dtype=torch.bfloat16):
                pred=net(x[ids,None],ctx)
            err.append((pred[:,0]-y[ids]).square().mean((1,2)).sqrt())
    row=dict(task=task,name=name,slot=slot,train=elapsed,steps=j,images=batch*j,
             peak=torch.cuda.max_memory_allocated(),rmse=float(torch.cat(err).mean()),params=nn)
    print('throughput',row,flush=True)
    put(root/f'{task}_{slot}_{name}.json',row)

def main(root,slot):
    parent=root.parent
    sys.path.insert(0,str(parent/'upstream'/'omni'))
    check(parent/'upstream','omni')
    torch.set_num_threads(1)
    task='sv' if slot<4 else 'sm'
    src=parent/'preview'/task
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cuda.matmul.allow_tf32=False
    if all((src/(s+'.npy')).is_file()for s in ('signal','pressure')):
        try:geometry(src,root/f'fit{slot}.npz',list(range((slot%4)*8,(slot%4+1)*8)),2304,96)
        except Exception:traceback.print_exc()
    x,y=[torch.from_numpy(np.load(src/(s+'.npy'))).cuda()for s in ('sparse','dense')]
    assert x.shape==y.shape==(2304,256,256)
    print('input_rmse',task,float((x-y).square().mean((1,2)).sqrt().mean()))
    for j in range(2):
        name=MODELS[(slot%4)+j*4]
        try:one(name,x,y,root,task,slot)
        except Exception:traceback.print_exc()
    print('complete',slot,flush=True)

if __name__=='__main__':main(Path(sys.argv[1]),int(sys.argv[2]))
