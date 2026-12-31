"""Paired mixed-source training, including a fresh H53 and its history adapter.

Use the same 245760 train / 81920 validation rows and CUDA optimizer per
slot. The early and late snapshots share a path and one initialization.
"""
from pathlib import Path
import math,sys,time,torch
from reach53.budget import configure,clock,snapshot,digest,purge,RATES
from reach53.schedule import snapshot as save_weights
from . import chart81 as ch,mixture81 as m,train80 as tr
from .registry import ar
ARMS=("Path81","Even81","History81","Chart81","Shuffled81")+ch.OTHERS
SEED=814106241
LIMIT=210.
UPDATES=32768
CUTS=(512,2048,8192,16384,UPDATES)
STAGE="train81a"


def fit(kind,data,seed,lr,limit=LIMIT,steps=UPDATES,batch=128,
        check=64,weight=0.,ema=True,graph=True,stream=None,factory=ch.make,loss_fn=m.loss):
    device=data.device
    graph=graph and device.type=="cuda"
    if graph and stream is None:
        current=torch.cuda.current_stream()
        s=torch.cuda.Stream()
        s.wait_stream(current)
        with torch.cuda.stream(s):
            try:
                return fit(kind,data,seed,lr,limit,steps,batch,check,weight,ema,
                           graph,s,factory,loss_fn)
            finally:current.wait_stream(s)
    assert steps%check==0 and check>=16
    if device.type=="cuda":torch.cuda.reset_peak_memory_stats()
    start=clock(device)
    torch.manual_seed(seed)
    net=factory(kind).to(device).train()
    init=clock(device)-start
    opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.013,betas=(.9,.98),
                          fused=graph,capturable=graph)
    rng=torch.Generator(device=device).manual_seed(seed*7+6)
    # The prefix has the same shape even if a faster model needs more draws.
    def sample():
        return torch.randint(len(data),(steps,batch),generator=rng,device=device)
    original=sample()
    order=original
    idx=torch.empty_like(order[0])
    states={k:snapshot(net)for k in (*CUTS,'time')}
    keys,live=zip(*net.named_parameters())
    avg=[a.detach().clone()for a in live]if ema else live
    setup=clock(device)-start
    def update():
        opt.zero_grad(set_to_none=True)
        loss=loss_fn(net,data.index_select(0,idx),weight)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
        opt.step()
        return loss.detach()
    @torch.no_grad()
    def store(label):
        for k,v in zip(keys,avg):
            states[label][k].copy_(v)
    rows=[]
    used={}
    n=0
    while True:
        if n>0 and n%steps==0:order=sample()
        idx.copy_(order[n%steps])
        if graph and n>=12:
            if n==12:
                tape=torch.cuda.CUDAGraph()
                with torch.cuda.graph(tape,stream=stream):
                    value=update()
            tape.replay()
        else:value=update()
        n+=1
        if ema and n%16==0:
            with torch.no_grad():
                a=max(.016,16./n)
                torch._foreach_mul_(avg,1.-a)
                torch._foreach_add_(avg,list(live),alpha=a)
        if n%check:continue
        elapsed=clock(device)-start
        rows.append((n,elapsed))
        if elapsed<=limit:
            store("time")
            used["time"]=[n,elapsed]
        if n in CUTS:
            store(n)
            used[n]=[n,elapsed]
        if n==check or n in CUTS:
            state=next(iter(opt.state.values()))["step"]
            val=float(value)
            if not math.isfinite(val) or int(state)!=n:
                raise ArithmeticError((kind,n,val,int(state)))
            print("fit",kind,n,round(elapsed,3),round(val,6),flush=True)
        if n>=steps and elapsed>limit:break
    assert set(used)==set((*CUTS,'time'))
    for snap in states.values():
        if not torch.stack([torch.isfinite(x).all()for x in snap.values()]).all():
            raise ArithmeticError(("nonfinite",kind))
    stats=dict(model=kind,seed=seed,batch=batch,lr=lr,init=init,setup=setup,ema=ema,
               used={str(k):z for k,z in used.items()},limit=limit,steps=steps,draw=digest(original),check=check,weight=weight,
               peak_bytes=torch.cuda.max_memory_allocated()if device.type=="cuda"else None,
               seconds=clock(device)-start,parameters=sum(v.numel()for v in net.parameters()),
               history=rows,final_loss=float(value))
    return net.eval(),stats,states


def run(root,i,home,quick=False):
    global CUTS
    configure()
    assert torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    start=clock("cuda")
    if quick:
        CUTS=(64,128,256)
        from . import source74 as src
        pieces=[]
        for g in src.l.GAPS:
            h,q,y=src.fetch(home,i,"choice",g,0)
            pieces.append(m.rows(h,q[:,0],g,y))
        train=valid=torch.cat(pieces)
    else:
        train=m.corpus(home,i,"field")
        valid=m.corpus(home,i,"choice")
    info=dict(slot=i,train=digest(train),valid=digest(valid),rows=[len(train),len(valid)])
    info["prepare"]=clock("cuda")-start
    print("source",i,info,flush=True)
    arms=("Path81","Attention81")if quick else ARMS
    for rate in ((1,)if quick else (1,0,2)):
        for k in range(len(arms)):
            arm=arms[(k+i+rate-1)%len(arms)]
            f=tr.make_path(root,i,arm,rate)
            if f.with_suffix(".json").exists():
                assert ar.get(f.with_suffix(".json"))["sha"]==ar.stamp(f.with_suffix(".pt"))
                continue
            purge()
            print("start",i,arm,rate,round(clock("cuda")-start,2),flush=True)
            net,stats,states=fit(arm,train,SEED+i,RATES[rate],
                          limit=4. if quick else LIMIT,steps=CUTS[-1])
            loss={}
            when=clock("cuda")
            for tag,state in states.items():
                net.load_state_dict(state,strict=True)
                if quick:
                    with torch.no_grad():
                        loss[str(tag)]=float(m.loss(net,valid[:512],0.))
                else:loss[str(tag)]=m.assess(net,valid)
            checks=clock("cuda")-when
            del net
            sha=save_weights(f.with_suffix(".pt"),states)
            del states
            ar.put(f.with_suffix(".json"),dict(**info,stats=stats,sha=sha,
                                      rate=rate,loss=loss,evaluation=checks))
            print("done",i,arm,rate,stats["used"]["time"],loss[str(CUTS[-1])],
                  round(clock("cuda")-start,2),flush=True)
    print("end",i,flush=True)


if __name__=="__main__":
    name,slot,path,*quick=sys.argv[1:]
    run(Path(name),int(slot),Path(path),quick==["quick"])
