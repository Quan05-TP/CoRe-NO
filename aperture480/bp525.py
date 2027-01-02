"""Matched sparse image fits on independent-array rows."""
import math,time,json,sys
from pathlib import Path
import numpy as np
import torch
from imaging525 import Translation,loss
from imagefit import tick,load,store
from contexts524 import TASKS
from stage import put,sha

def candidates(home,task,split):
    base=home/'linear524'/task
    p=base/(split+'.npy')
    cfg=json.loads(p.with_suffix('.json').read_bytes())
    assert sha(base/'estimators.pt')==cfg['coefficients'] and sha(p)==cfg['sha256']
    x=np.load(p,mmap_mode='c')
    assert x.dtype==np.float16 and list(x.shape)==cfg['shape']
    return torch.from_numpy(x).cuda(),cfg['sha256']

@torch.no_grad()
def predict(net,x,c,batch=16):
    net.eval()
    start=tick()
    a=[]
    for i in range(0,len(x),batch):
        a.append(net(x[i:i+batch],c[i:i+batch].float())[:2])
    pred,risk=[torch.cat(v)for v in zip(*a)]
    assert torch.isfinite(pred).all() and torch.isfinite(risk).all()
    return pred,risk,tick()-start

def execute(root,slot,task,arm,seed,steps,seconds,width=64,depth=3,lr=.00058,batch=16,
            coef=.005,risk=.0003,factory=Translation,charge_setup=False):
    request=seconds
    if charge_setup:assert seconds>0 and not steps
    assert bool(steps)^bool(seconds)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=True
    torch.cuda.reset_peak_memory_stats()
    label=f'{task}_{arm}_{seed}'
    cfg=root/(label+'.json')
    w=cfg.with_suffix('.pt')
    v=cfg.with_suffix('.npz')
    if cfg.is_file():
        r=json.loads(cfg.read_bytes())
        assert sha(w)==r['weights'] and sha(v)==r['outputs']
        assert r.get('charge_setup',False)==charge_setup
        assert (r['seed'],r['seconds'],r['limit'],r['batch'],r['width'],r['depth'],r['coef'],r['risk'],r['lr'])==(
               seed,seconds,steps,batch,width,depth,coef,risk,lr)
        return
    print('loading',label,flush=True)
    home=root.parent
    st=tick()
    (x,y,xt,yt),source=load(home,task,False,time.monotonic()+7200)
    c,c0=candidates(home,task,'train')
    ct,c1=candidates(home,task,'val')
    assert len(c)==len(x)==len(y) and len(ct)==len(xt)==len(yt)
    torch.manual_seed(seed)
    net=factory(arm,width,depth).cuda().to(memory_format=torch.channels_last)
    g=torch.Generator(device=x.device).manual_seed(71*seed+1733)
    opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.0005,betas=(.9,.98),foreach=True)
    t=tick()
    print('ready',label,x.shape,round(t-st,3),flush=True)
    if charge_setup:
        seconds=request-(t-st)
        assert seconds>5,(request,t-st)
    j=dt=0
    net.train()
    while True:
        j+=1
        ids=torch.randint(len(x),(batch,),device=x.device,generator=g)
        opt.zero_grad(set_to_none=True)
        obj,rm,rr=loss(net,x[ids],c[ids].float(),y[ids],coef,risk)
        obj.backward()
        gn=torch.nn.utils.clip_grad_norm_(net.parameters(),.25)
        f=j/steps if steps else dt/seconds
        opt.param_groups[0]['lr']=lr*min(1.,.06+j/320.)*(.516+.484*math.cos(math.pi*f))
        opt.step()
        if j==1 or j%20==0 or j==steps or (seconds and dt>=seconds-4.):
            dt=tick()-t
            if j==1 or j%1000==0:
                assert torch.isfinite(obj) and torch.isfinite(gn)
                print('step',label,j,round(dt,3),round(float(rm),7),round(float(rr),5),flush=True)
            if (steps and j>=steps)or(seconds and dt>=seconds):break
    assert torch.isfinite(obj) and torch.isfinite(gn)
    del x,y,c
    pred,logrisk,wall=predict(net,xt,ct)
    e=pred-yt
    rmse=e.square().mean((1,2)).sqrt()
    with v.open('wb')as f:np.savez(f,pred=pred.cpu().numpy(),rmse=rmse.cpu().numpy())
    info=dict(task=task,arm=arm,seed=seed,slot=slot,parameters=sum(p.numel()for p in net.parameters()),
              source=source,candidates=[c0,c1],steps=j,train=dt,seconds=request,limit=steps,setup=t-st,
              charge_setup=charge_setup,fit_limit=seconds,
              inference=wall,peak=torch.cuda.max_memory_allocated(),width=width,depth=depth,batch=batch,
              lr=lr,coef=coef,risk=risk,rmse=float(rmse.mean()),mae=float(e.abs().mean()),
              weights=store(w,net),outputs=sha(v))
    put(cfg,info)
    print('done',label,j,round(dt,2),info['rmse'],flush=True)

if __name__=='__main__':
    root,slot=Path(sys.argv[1]),int(sys.argv[2])
    modes=sys.argv[3].split(',')
    assert len(modes)==2
    execute(root,slot,TASKS[slot%4],modes[slot//4],int(sys.argv[4]),int(sys.argv[5]),int(sys.argv[6]),
            width=int(sys.argv[7]),depth=int(sys.argv[8]),coef=float(sys.argv[9]))
