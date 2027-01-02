"""SCD train-only speed/optimization comparison. Does not use validation or test."""
from pathlib import Path
import torch,numpy as np,sys,time,traceback,math
from restoration import Image,context
from stage import put
from timings import tick
from sources import check

def main(root,i):
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cuda.matmul.allow_tf32=False
    task=('sv','sm')[i//4]
    kind=('res','geom','naf','band')[i%4]
    src=root.parent/'preview'/task
    x,y=(torch.from_numpy(np.load(src/(s+'.npy'))).cuda() for s in ('sparse','dense'))
    n=2048
    assert len(x)==len(y)==2304
    seed=24981
    torch.manual_seed(seed)
    model=Image(kind).cuda().to(memory_format=torch.channels_last)
    rng=torch.Generator(device='cuda').manual_seed(99731)
    opt=torch.optim.AdamW(model.parameters(),lr=.0006,weight_decay=.001,foreach=True)
    t=tick()
    elapsed=0.
    budget=420.
    j=0
    while True:
        j+=1
        opt.zero_grad(set_to_none=True)
        ii=torch.randint(n,(16,),generator=rng,device='cuda')
        with torch.autocast('cuda',dtype=torch.bfloat16):
            pred=model(x[ii,None])
        e=pred[:,0]-y[ii]
        loss=e.square().mean()+.002*e.abs().mean()
        loss.backward()
        g=torch.nn.utils.clip_grad_norm_(model.parameters(),.1)
        lr=.00055*min(1.,.10+j/210.)*(.52+.48*math.cos(math.pi*elapsed/budget))
        opt.param_groups[0]['lr']=lr
        opt.step()
        if j==1 or j%20==0:
            elapsed=tick()-t
            if j==1 or j%500==0:
                print('opt',task,kind,j,round(elapsed,2),float(e.square().mean().sqrt()),float(g),flush=True)
            if elapsed>=budget:break
    model.eval()
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        p=torch.cat([model(z[:,None])[:,0] for z in x[n:].split(16)])
    rmse=float((p-y[n:]).square().mean((1,2)).sqrt().mean())
    assert np.isfinite(rmse)
    row=dict(kind=kind,task=task,j=j,train=elapsed,rmse=rmse,seed=seed)
    put(root/f'r{i}.json',row)
    print('end',row,flush=True)

if __name__=='__main__':main(Path(sys.argv[1]),int(sys.argv[2]))
