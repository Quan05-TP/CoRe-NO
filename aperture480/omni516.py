"""Evaluate the pinned PA OmniNet with a 16-example training-only context."""
import sys,time,json,math
from pathlib import Path
import numpy as np
import torch
from contexts516 import Omni,ctx16,patch
from imagefit import load,context,tick,store,check
from stage import put,sha

@torch.no_grad()
def predict(net,task,x,y,query,batch=6):
    assert len(x)==len(y) and len(y)>32
    if task[0]=='s':assert len(x)==14000
    else:assert len(x)==8*2802
    net.eval()
    out=[]
    t=tick()
    with torch.autocast('cuda',dtype=torch.bfloat16):
        for q in query.split(batch):
            out.append(patch(net(q[:,None],ctx16(task,x,y,len(q)))))
    v=torch.cat(out)
    assert torch.isfinite(v).all()
    return v,tick()-t

def execute(root,task,slot,seed,seconds,recipe='paper',batch=16):
    parent=root.parent
    check(parent/'upstream','omni')
    sys.path.insert(0,str(parent/'upstream'/'omni'))
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=True
    torch.cuda.reset_peak_memory_stats()
    label=f'{task}_omni16_{recipe}_{seed}'
    cfg=root/(label+'.json')
    dest=cfg.with_suffix('.pt')
    pred=cfg.with_suffix('.npz')
    if cfg.exists():
        m=json.loads(cfg.read_bytes())
        assert sha(dest)==m['weights'] and sha(pred)==m['outputs'] and m['seconds']==seconds
        return
    print('loading',label,flush=True)
    values,source=load(parent,task,False,time.monotonic()+14400)
    x,y,xv,yv=values
    torch.manual_seed(seed)
    net=Omni().cuda().to(memory_format=torch.channels_last)
    base=.0001 if recipe=='paper' else .00032
    opt=torch.optim.Adam(net.parameters(),lr=base,foreach=True)
    gen=torch.Generator(device=x.device).manual_seed(71*seed+1733)
    init=tick()
    dt=j=0
    while True:
        j+=1
        ids=torch.randint(len(x),(batch,),generator=gen,device=x.device)
        ctx=context(x,y,ids,seed,len(x))
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            v=net(x[ids,None],ctx)
        if recipe=='paper':loss=net.compare(v,y[ids])
        elif recipe=='rmse':loss=(patch(v)-y[ids]).square().mean((1,2)).sqrt().mean()
        else:raise ValueError(recipe)
        loss.backward()
        gn=torch.nn.utils.clip_grad_norm_(net.parameters(),.5)
        opt.param_groups[0]['lr']=base*(.535+.465*math.cos(math.pi*dt/seconds))
        opt.step()
        if j==1 or j%10==0 or dt>seconds-4:
            dt=tick()-init
            if j==1 or j%500==0:
                assert torch.isfinite(loss) and torch.isfinite(gn)
                print('step',label,j,round(dt,3),float(loss),flush=True)
            if dt>=seconds:break
    out,cost=predict(net,task,x,y,xv)
    rmse=(out-yv).square().mean((1,2)).sqrt()
    with pred.open('wb')as f:np.savez(f,pred=out.cpu().numpy(),rmse=rmse.cpu().numpy())
    r=dict(task=task,seed=seed,slot=slot,method='omni16',recipe=recipe,source=source,
        seconds=seconds,batch=batch,lr=base,limit=0,steps=j,train=dt,inference=cost,rmse=float(rmse.mean()),
        peak=torch.cuda.max_memory_allocated(),parameters=sum(p.numel() for p in net.parameters()),
        weights=store(dest,net),outputs=sha(pred))
    put(cfg,r)
    print('done',label,j,dt,r['rmse'],flush=True)

if __name__=='__main__':
    i=int(sys.argv[2])
    execute(Path(sys.argv[1]),['sv','sm','rs','rm'][i%4],i,int(sys.argv[3]),int(sys.argv[4]),
            'paper' if i<4 else 'rmse')
