"""Train and score one immutable recipe. Local checkpoints are never downloaded."""
from pathlib import Path
from collections import defaultdict
import contextlib,json,math,os,random,time
import numpy as np
import torch
from episodes import View,require,digest,support,batch,to_tensor
from network import create,ResponseOperator

XC=('RP','RW','RN')


def atomic(path,writer):
    tmp=path.with_name('.'+path.name+'.'+str(os.getpid())+'.tmp')
    writer(tmp)
    os.replace(tmp,path)


def dump(path,doc):
    atomic(path,lambda p:p.write_text(json.dumps(doc,allow_nan=False,indent=2)+'\n',encoding='utf8'))


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def checkpoint(path,obj):
    atomic(path,lambda p:torch.save(obj,p))


def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)


def amp(args,device):
    if device.type=='cuda' and args.bf16:
        return torch.autocast('cuda',dtype=torch.bfloat16)
    return contextlib.nullcontext()


def make(row,train,args,device):
    net=create(row['method'],row['task'],train.din,train.dout,args.width)
    if row['task'] in ('OP','OD','ON') and hasattr(net,'grid_size'):
        net.grid_size=128
    return net.to(device)


def scores(losses,groups,scale):
    by=defaultdict(list)
    for g,v in zip(groups,losses):by[str(g)].append(v)
    mean={k:np.stack(v).mean(0) for k,v in by.items()}
    mse=np.stack(list(mean.values())).mean(0)
    return dict(error=float(np.sqrt(mse.mean())),physical_rmse=(np.sqrt(mse)*scale).tolist(),
                groups=len(mean),mse_by_group={k:v.tolist() for k,v in mean.items()})


@torch.no_grad()
def evaluate(net,train,view,args,device,seed,final=False,k=None,x_override=None):
    net.eval()
    losses=[]
    n=view.n if final or not args.val_cases else min(view.n,args.val_cases)
    ids=np.random.default_rng(1381).permutation(view.n)[:n] if n<view.n else np.arange(n)
    coverage=width=denom=0.
    rel=[]
    ch=np.empty_like(view.y) if final and view.task=='CH' else None
    core_losses=[]
    for start in range(0,n,args.batch):
        rows=ids[start:start+args.batch]
        if x_override is None:
            xt=view.observations(rows)
        else:
            xt=(x_override[rows]-view.xm)/view.xs
            if view.task in ('AR','AA','AG'):xt[...,8]*=xt[...,7]
        x=to_tensor(xt,device)
        ctx=support(train,np.random.default_rng(seed+313),args.support if k is None else k,
                                        args.support_points,device,len(rows))
        sums=np.zeros((len(rows),view.dout))
        truth_norm=np.zeros_like(sums)
        denom_case=np.zeros((len(rows),1))
        core_denom=np.zeros_like(denom_case)
        core_sum=np.zeros_like(sums)
        for a in range(0,view.Q,args.chunk):
            sl=slice(a,a+args.chunk)
            qt=view.q[rows,sl] if view.q.ndim==3 else np.repeat(view.q[None,sl],len(rows),axis=0)
            weights=np.ones(qt.shape[:2],dtype=np.float64)
            if view.mask is not None:weights*=view.mask[rows,sl]
            if view.weight is not None:
                weights*=view.weight[sl] if view.weight.ndim==1 else view.weight[rows,sl]
            if not weights.any():continue
            spread=None
            q=to_tensor(qt,device)
            with amp(args,device):
                if isinstance(net,ResponseOperator):
                    m,local,shared,noise=net.moments(x,q,ctx)
                    spread=(local+shared+noise).sqrt().cpu().numpy()
                else:
                    m=net(x,q,ctx)
            pred=m.float().cpu().numpy()
            truth=view.y[rows,sl]
            require(pred.shape==truth.shape and np.isfinite(pred).all(),'invalid prediction')
            diff=pred-(truth-view.ym)/view.ys
            if ch is not None:ch[rows,sl]=pred*view.ys+view.ym
            w=weights[:,:,None]
            if view.core is not None and view.task!='AF' and final:
                cw=w*view.core[rows,sl,None]
                core_sum+=(diff**2*cw).sum(1)
                core_denom+=cw.sum(1)
            if spread is not None:
                radius=1.64485362695*spread
                coverage+=((np.abs(diff)<=radius)*w).sum()
                width+=(2*radius*w).sum()
                denom+=weights.sum()*view.dout
            sums+=(np.square(diff)*w).sum(1)
            truth_norm+=((truth/view.ys)**2*w).sum(1)
            denom_case+=w.sum(1)
        require((denom_case>0).all(),"empty query set")
        losses.extend(sums/denom_case)
        if view.core is not None and view.task!='AF' and final:
            require((core_denom>0).all(),'empty core')
            core_losses.extend(core_sum/core_denom)
        rel.extend(np.sqrt(sums/np.maximum(truth_norm,1e-12)))
    if view.stations is not None:
        from lake_metric import lake_scores
        out=lake_scores(np.asarray(losses),view.groups[ids],view.stations[ids],view.cells[ids],view.ys)
    else:
        out=scores(losses,view.groups[ids],view.ys)
    out.update(cases=n,mean_relative_l2=np.mean(rel,axis=0).tolist())
    if denom:out.update(raw_normal_90_coverage=float(coverage/denom),mean_standardized_width=float(width/denom))
    if core_losses:out['core']=scores(core_losses,view.groups[ids],view.ys)
    if ch is not None:
        from cht.score import diagnostic
        out['thermal']=diagnostic(view.base,view.name,ch)
    if not final:out.pop('mse_by_group')
    return out


def fit(row,folder,args,device):
    start=time.monotonic()
    folder.mkdir(parents=True,exist_ok=True)
    seed=row['seed']
    seed_all(seed)
    rng=np.random.default_rng(seed)
    task=row['task']
    training=[]
    for t in (XC if task=='XC' else (task,)):
        tr=View(args.data,t,'train')
        va=View(args.data,t,'val',tr)
        training.append((tr,va))
    train,val=training[0]
    require(all((tr.din,tr.dout)==(train.din,train.dout) for tr,_ in training),'cross-task shape')
    net=make(row,train,args,device)
    params=sum(p.numel() for p in net.parameters())
    opt=torch.optim.AdamW(net.parameters(),lr=args.lr,weight_decay=1e-4)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=args.steps,eta_min=args.lr*.05)
    path=folder/'best.pt'
    last=folder/'last.pt'
    begin=0
    prior_seconds=0.
    history=[]
    best=math.inf
    if last.exists():
        st=torch.load(last,map_location='cpu',weights_only=True)
        net.load_state_dict(st['network'])
        opt.load_state_dict(st['opt'])
        schedule.load_state_dict(st['sched'])
        begin=st['step']
        prior_seconds=st.get('seconds',0.)
        history=st['history']
        best=st['best']
        rng.bit_generator.state=st['rng']
        torch.random.set_rng_state(st['torch'])
        if device.type=='cuda': torch.cuda.set_rng_state(st['cuda'],device)
        if not path.exists() or digest(path)!=st['best_sha']:
            checkpoint(path,st['best_state'])
        del st
    for step in range(begin+1,args.steps+1):
        tr,_=training[(step-1)%len(training)]
        x,q,ctx,y=batch(tr,rng,args,device)
        net.train()
        opt.zero_grad(set_to_none=True)
        with amp(args,device):
            if hasattr(net,'loss'):loss=net.loss(x,q,ctx,y)
            else:loss=(net(x,q,ctx).float()-y).square().mean()
        if not torch.isfinite(loss): raise FloatingPointError(f'loss at {step}')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if step%args.validate and step!=args.steps:continue
        # Keep validation from perturbing the optimization RNG sequence.
        with torch.random.fork_rng(devices=[device.index] if device.type=='cuda' else []):
            torch.manual_seed(seed+11)
            reports=[evaluate(net,t,v,args,device,seed) for t,v in training]
        err=float(np.mean([v['error'] for v in reports]))
        history.append(dict(step=step,train_loss=float(loss.detach()),validation=reports,score=err))
        if err<best:
            checkpoint(path,net.state_dict())
            best=err
        checkpoint(last,dict(network=net.state_dict(),opt=opt.state_dict(),sched=schedule.state_dict(),
             step=step,history=history,best=best,best_sha=digest(path),seconds=prior_seconds+time.monotonic()-start,
             best_state=torch.load(path,map_location='cpu',weights_only=True),
             rng=rng.bit_generator.state,torch=torch.random.get_rng_state(),
             cuda=torch.cuda.get_rng_state(device) if device.type=='cuda' else None))
        dump(folder/'progress.json',dict(step=step,steps=args.steps,best=best,seconds=prior_seconds+time.monotonic()-start))
    result=dict(run=row['run'],seed=seed,parameters=params,history=history,
                checkpoint=path.name,sha256=digest(path),seconds=prior_seconds+time.monotonic()-start,
                peak_bytes=torch.cuda.max_memory_allocated(device) if device.type=='cuda' else None)
    dump(folder/'fit.json',result)
    return result


def final_score(row,folder,args,device,frozen):
    rec=frozen[row["run"]]
    path=folder/rec['checkpoint']
    require(digest(path)==rec['sha256'],'checkpoint changed after freeze')
    seed=row['seed']
    seed_all(seed)
    task=row['task']
    t='RD' if task=='XC' else task
    train=View(args.data,t,'train')
    test=View(args.data,t,'test',train)
    net=make(row,train,args,device)
    net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    result={}
    if task=='XC':
        # No scaling estimated from undisclosed held-out Darcy labels. Each
        # context count is nested; statistics come from its visible pairs only.
        for k in (0,1,4,16):
            require(train.n>=16,'Darcy context too small')
            subset=np.random.default_rng(seed+313).choice(train.n,16,replace=False)[:k]
            from copy import copy
            from episodes import standard
            bank=copy(train)
            bank.x,bank.y,bank.n=train.x[subset],train.y[subset],k
            if train.q.ndim==3:bank.q=train.q[subset]
            if k:
                if args.support_points<train.Q:
                    points=np.random.default_rng(seed+700).choice(train.Q,args.support_points,replace=False)
                    bank.q=bank.q[points] if bank.q.ndim==2 else bank.q[:,points]
                    bank.y=bank.y[:,points]
                    bank.Q=len(points)
                bank.xm,bank.xs=standard(bank.x)
                bank.xm[:2],bank.xs[:2]=0.,1.
                bank.ym,bank.ys=standard(bank.y)
            else:
                bank.xm,bank.xs=np.zeros(train.din,'f'),np.ones(train.din,'f')
                bank.ym,bank.ys=np.zeros(train.dout,'f'),np.ones(train.dout,'f')
            test.xm,test.xs,test.ym,test.ys=bank.xm,bank.xs,bank.ym,bank.ys
            result[str(k)]=evaluate(net,bank,test,args,device,seed,final=True,k=k)
    else:
        result['test']=evaluate(net,train,test,args,device,seed,final=True)
        base=args.data/t
        for file in sorted(base.glob('view_*.npz')):
            with np.load(file,allow_pickle=False) as v:
                require(np.array_equal(v['group'],test.groups),'view order mismatch')
                result[file.stem]=evaluate(net,train,test,args,device,seed,final=True,x_override=v['x'])
        for file in sorted(base.glob('test_*.npz'))+list(base.glob('confirm.npz'))+list(base.glob('ood.npz')):
            if file.name=='test_transport.npz': continue
            v=View(args.data,t,file.stem,train)
            result[file.stem]=evaluate(net,train,v,args,device,seed,final=True)
            if file.name=='confirm.npz':
                for alt in sorted(base.glob('confirm_view_*.npz')):
                    with np.load(alt,allow_pickle=False) as z:
                        require(np.array_equal(z['group'],v.groups),'confirmation order mismatch')
                        result[alt.stem]=evaluate(net,train,v,args,device,seed,final=True,x_override=z['x'])
    dump(folder/'scores.json',dict(run=row['run'],checkpoint_sha256=rec['sha256'],views=result))
