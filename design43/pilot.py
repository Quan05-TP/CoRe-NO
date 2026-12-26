"""GPU development runs, restricted to simulation roles zero and one."""
from time import perf_counter
import numpy as np
import torch
from . import waves as W,laboratory as L,response as R,transport as T


def design(n,device,pre=7):
    # Mixture of random sites, installed sites and early stopping.
    pos=torch.rand(n,288,device=device)
    pos[:n//4,:8]+=1.
    ids=pos.topk(pre,dim=1).indices
    count=torch.randint(0,pre+1,(n,1),device=device)
    ids=ids.masked_fill(torch.arange(pre,device=device)[None]>=count,-1)
    return ids


def fit(model,data,steps=4096,batch=160,lr=.0012,every=512,save=None,callback=None):
    device=data.device
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.012,fused=device.type=="cuda")
    schedule=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=lr,total_steps=steps,pct_start=.075,
                      cycle_momentum=False,div_factor=7.,final_div_factor=9.)
    start=perf_counter()
    model.train()
    acc=0.
    for k in range(steps):
        ids=torch.randint(0,len(data),(batch,),device=device)
        x=data.index_select(0,ids)
        picks=design(batch,device)
        loss=model.loss(x,picks)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        schedule.step()
        acc=acc+loss.detach()
        if (k+1)%every==0 or k+1==steps or k==1:
            val=float(acc/((k%every)+1))
            print("step",k+1,round(val,6),round(perf_counter()-start,2),flush=True)
            if not np.isfinite(val):raise ValueError("nonfinite")
            if k==1:continue
            acc=0.
            if callback:callback(model,k+1)
            if save:torch.save(model.state_dict(),save)
    return model.eval()


@torch.no_grad()
def predict(model,obs,mode,forced=None,cap=8):
    assert obs.shape[1]==355
    q=model(obs[:,:67])
    n=len(obs)
    ask=T.Queries(obs[:,67:])
    used=torch.zeros(n,288,dtype=torch.bool,device=obs.device)
    ids=raw=None
    fields=[]
    estimates=[]
    for i in range(9):
        mean,var,beta,g=R.marginal(q,ids,raw)
        fields.append(mean[:,288:]*q.amp)
        if i==8:break
        value=model.reward(q,mean,var,beta,g)
        if mode=="Cov":value=g
        if mode=="Volume":value=var
        if mode=="Open":
            if i==0:before=value
            value=before
        if forced is None:
            bad=used
            if cap<8:
                bad=used|((used[:,8:].sum(1,keepdim=True)>=cap)&(~model.enc.old))
            j=value.masked_fill(bad,-torch.inf).argmax(1)
        else:j=forced[:,i]
        estimates.append(value.gather(1,j[:,None]))
        obs_j=ask.ask(j)
        used.scatter_(1,j[:,None],True)
        ids=j[:,None]if ids is None else torch.cat([ids,j[:,None]],1)
        raw=obs_j if raw is None else torch.cat([raw,obs_j],1)
    return torch.stack(fields,1),ask.design(),torch.cat(estimates,1)


def summary(y,f,m):
    ratio=[]
    for j in range(6):
        k=m[:,0]*3+m[:,1]==j
        v=y[k].astype(float)
        g=f[k].astype(float)
        ratio.append(np.linalg.norm(g-v,axis=-1).mean()/np.linalg.norm(v,axis=-1).mean())
    return np.array([np.mean(ratio[:3]),np.mean(ratio[3:]),*ratio])


def evaluate(model,x,m,policies=("Effect","Cov","Original","Volume","Open","Inner","Spread","Uniform"),batch=512):
    device=next(model.parameters()).device
    inst=L.instrument()
    model.eval()
    for mode in policies:
        p=None
        if mode in ("Original","Inner","Spread"):
            p=np.tile(inst.spatial(mode),(len(x),1))
        if mode=="Uniform":
            p=np.random.default_rng(43333).random((len(x),288)).argsort(1)[:,:8]
        if p is not None:p=torch.as_tensor(p,device=device,dtype=torch.long)
        res=[predict(model,torch.as_tensor(x[i:i+batch,:355],device=device),
                     mode,None if p is None else p[i:i+batch])for i in range(0,len(x),batch)]
        f,idx,val=[torch.cat(a,0).cpu().numpy()for a in zip(*res)]
        assert np.isfinite(f).all()
        if mode==policies[0]:
            print("Prefix",summary(x[:,355:],f[:,0],m).round(5),flush=True)
        print(mode,summary(x[:,355:],f[:,-1],m).round(5),
              np.mean(idx<8).round(3),round(float(np.mean(val)),5),flush=True)
    model.train()


def run(base,name,seed=43143,steps=4096,device="cuda",batch=160,lr=.0012,**kw):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    data,_=W.load(base/"physics",0)
    x,m=W.load(base/"physics",1)
    train=torch.tensor(data,device=device)
    model=R.Effect(**kw).to(device)
    print(name,seed,steps,sum(p.numel()for p in model.parameters()),flush=True)
    def screen(model,k):
        policies=("Effect","Cov","Original") if k<steps else ("Effect","Cov","Original","Volume","Open","Inner","Spread","Uniform")
        evaluate(model,x,m,policies)
    return fit(model,train,steps,batch,lr,every=1024,save=base/(name+".pt"),callback=screen)
