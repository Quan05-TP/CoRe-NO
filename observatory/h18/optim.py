"""Time-capped H15 optimization with one sampler change for neighboring windows."""
import torch,math,time
from ..h15.fit import bundle,state,elapsed,evaluate,seedall,forward,op,rms,norm

def sample(chunks,n,gen,npaired):
    if n%len(chunks) or (n//len(chunks))%2 or not 0<=npaired<=len(chunks):raise ValueError("batch")
    m=n//len(chunks)
    ix=[]
    for j,k in enumerate(chunks):
        def draw(limit,size):return torch.randint(limit,(size,),generator=gen,device=gen.device)
        if j<len(chunks)-npaired:
            ids=draw(k,m)
        else:
            if k%2:raise ValueError("dangling neighbor")
            a=draw(k//2,m//2)*2
            ids=torch.stack([a,a+1],1).flatten()
        ix.append(ids+sum(chunks[:j]))
    return torch.cat(ix)

def train(model,fit,dev,seed,arm,cap=16.,batch=256,limit=12000,base=0.,formal=False,
          warm_lr=.0017,freeze=False,fixed_steps=512,objective=None,anneal=False,npaired=0):
    """One common optimization rule. Charge all work in this function.

    Validation and graph preparation are inside the clock. Checkpoint at
    the same early work counts, plus periodic late checks. Accept weights
    only if validation finishes before the deadline.
    """
    seedall(seed)
    elapsed(0.)
    begin=time.monotonic()
    (z,y,_),counts=bundle(fit,seed,arm)
    groups=[]
    for x,d in dev:
        a,s=norm(x)
        groups.append((a,d,s))
    g=torch.Generator(device="cuda").manual_seed(491+seed)
    ema=getattr(model,"update_teacher",None)
    p=[p for p in model.parameters()if p.requires_grad]
    opt=torch.optim.AdamW(p,lr=warm_lr,weight_decay=.001,fused=True)
    ids=torch.arange(batch,device="cuda")%len(z)
    def step():
        zz,yy=z.index_select(0,ids),y.index_select(0,ids)
        if objective is not None:
            loss=objective(model,zz,yy)
        elif isinstance(model,op.Transport):
            loss=op.loss(model,zz,yy)
        else:loss=op.objective(model(zz),yy)
        loss.backward()
        return loss
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        step()
    opt.zero_grad(set_to_none=True)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):
        loss=step()
    graph.replay()
    best=math.inf
    saved=None
    fixed=None
    beststep=-1
    steps=0
    record=[]
    block=16
    updates=0.
    events=[torch.cuda.Event(enable_timing=True)for _ in range(2)]

    @torch.no_grad()
    def check():
        nonlocal saved,beststep,best,fixed
        model.eval()
        values=[]
        for a,d,s in groups:
            v=evaluate(model,a)*s
            values.append(float(rms(v-d).mean()/rms(d).mean()))
        err=sum(values)/len(values)
        if not math.isfinite(err):raise FloatingPointError(arm)
        snap=state(model) if err<best or (formal and steps==fixed_steps) else None
        now=base+elapsed(begin)
        if now<=cap:
            record.append([steps,now,err,values])
            if err<best:
                best=err
                saved=snap
                beststep=steps
            if steps==fixed_steps:fixed=snap if formal else saved
        model.train()
        return now
    now=base+elapsed(begin)
    if isinstance(model,op.Transport) and not formal:now=check()
    last=now
    step_rate=.0005
    stop=cap-(.25 if formal else 0.)
    while now+step_rate*block<stop and steps<limit:
        if anneal and steps>=fixed_steps:
            # Use a warm-up plateau through the matched-work checkpoint.
            progress=max(0.,min(1.,(now-fixed_time)/max(.01,stop-fixed_time)))
            opt.param_groups[0]["lr"]=warm_lr*(.12+.88*.5*(1+math.cos(math.pi*progress)))
        events[0].record()
        draws=sample(counts,batch*block,g,npaired).view(len(counts),block,-1).transpose(0,1).reshape(block,batch)
        for idx in draws.unbind(0):
            ids.copy_(idx)
            graph.replay()
            opt.step()
            if ema is not None:ema()
        events[1].record()
        events[1].synchronize()
        dt=events[0].elapsed_time(events[1])*.001
        updates+=dt
        step_rate=dt/block
        if dt<=0 or not math.isfinite(float(loss)):
            raise FloatingPointError((arm,steps))
        steps+=block
        now=base+elapsed(begin)
        if formal:
            if steps in (64,256,fixed_steps,1024,2048,4096,8192,16384,32768,65536) or (steps>fixed_steps and now-last>=cap*.12):
                now=last=check()
            if steps==fixed_steps:fixed_time=now
        elif steps in (16,32,64,128,256,512,1024,2048,4096,8192) or (steps>512 and now-last>=cap*.13):
            now=last=check()
    if now<cap and (not record or steps!=record[-1][0]):check()
    if saved is None:raise ValueError(("no checkpoint",arm,cap,base,elapsed(begin)))
    model.load_state_dict(saved)
    model.eval()
    return dict(seed=seed,arm=arm,params=sum(t.numel()for t in p),prework=base,cap=cap,
        funding=base+elapsed(begin),updates=updates,steps=steps,chosen=beststep,
        checks=record,dev=best,batch=batch,fixed_steps=fixed_steps if fixed is not None else None,
        anneal=anneal,lr=warm_lr),saved,fixed
