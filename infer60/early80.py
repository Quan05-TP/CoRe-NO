"""Fresh repeats for optional source-only early stopping.

The fixed-step and time main comparisons remain untouched. Same optimizer,
seeds, batch stream prefix and validation size for all architectures.
The shortened fit() below is adapted from reach53.budget.fit.
"""
import torch,math,sys
from pathlib import Path
from reach53.budget import configure,clock,snapshot,digest,purge,RATES
from reach53.schedule import snapshot as save_weights
from . import train80 as tr,network80 as net,pencil80 as pencil
from .registry import ar

CUTS=(256,1024,4096,8192)
NEW=("Pencil80","Even80","Shuffle80","Instant80")
ARMS=net.ARMS+NEW
LONG="pencil80a"
EARLY="early80a"


def fit(kind,data,seed,lr,steps=8192,batch=128,
        check=64,weight=0.,ema=True,graph=True,stream=None,factory=pencil.make,loss_fn=net.loss):
    device=data.device
    graph=graph and device.type=="cuda"
    if graph and stream is None:
        current=torch.cuda.current_stream()
        s=torch.cuda.Stream()
        s.wait_stream(current)
        with torch.cuda.stream(s):
            try:
                return fit(kind,data,seed,lr,steps,batch,check,weight,ema,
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
    states={k:snapshot(net)for k in CUTS}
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
        if n in CUTS:
            store(n)
            used[n]=[n,elapsed]
        if n==check or n in CUTS:
            state=next(iter(opt.state.values()))["step"]
            val=float(value)
            if not math.isfinite(val) or int(state)!=n:
                raise ArithmeticError((kind,n,val,int(state)))
            print("fit",kind,n,round(elapsed,3),round(val,6),flush=True)
        if n>=steps:break
    assert tuple(used)==CUTS
    for snap in states.values():
        if not torch.stack([torch.isfinite(x).all()for x in snap.values()]).all():
            raise ArithmeticError(("nonfinite",kind))
    stats=dict(model=kind,seed=seed,batch=batch,lr=lr,init=init,setup=setup,ema=ema,
               used=used,limit=None,steps=steps,draw=digest(original),check=check,weight=weight,
               peak_bytes=torch.cuda.max_memory_allocated()if device.type=="cuda"else None,
               seconds=clock(device)-start,parameters=sum(v.numel()for v in net.parameters()),
               history=rows,final_loss=float(value))
    return net.eval(),stats,states


def train(root,i,home):
    configure()
    assert torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    begin=clock("cuda")
    src=tr.corpus(home,i,"field")
    prep=clock("cuda")-begin
    val=tr.corpus(home,i,"choice")
    info=dict(train=digest(src),valid=digest(val),slot=i,prepare=prep)
    for r in (1,0,2):
        for k in range(len(ARMS)):
            arm=ARMS[(k+i+r-1)%len(ARMS)]
            path=tr.make_path(root,i,arm,r)
            if path.with_suffix(".json").exists():
                assert ar.get(path.with_suffix(".json"))["sha"]==ar.stamp(path.with_suffix(".pt"))
                continue
            purge()
            print("start",i,arm,r,round(clock("cuda")-begin,2),flush=True)
            model,stats,states=fit(arm,src,seed=tr.SEED+i,lr=RATES[r])
            v={}
            for label,state in states.items():
                model.load_state_dict(state,strict=True)
                v[label]=tr.evaluate(model,val)
            del model
            sig=save_weights(path.with_suffix(".pt"),states)
            del states
            ar.put(path.with_suffix(".json"),dict(**info,rate=r,stats=stats,loss=v,sha=sig))
            print("done",i,arm,r,v,round(clock("cuda")-begin,3),flush=True)
    print("end",i,flush=True)


if __name__=="__main__":
    job,slot,path,*mode=sys.argv[1:]
    if job==EARLY:train(Path(job),int(slot),Path(path))
    else:
        assert job==LONG or mode==["quick"]
        tr.train(Path(job),int(slot),Path(path),mode==["quick"],NEW,pencil.make)
