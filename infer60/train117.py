"""Full exterior features and ambiguity groups with explicit costs.

Each optimizer step processes 64 pairs or pseudopairs (128 examples).
The source data and the independently selected checkpoints are common
to every method, including the model with the extra loss switched off.
"""
from pathlib import Path
import sys,time,torch
from reach53.budget import configure,clock,snapshot,digest,purge,RATES
from reach53.schedule import snapshot as save_weights
from . import reader117 as m,current117 as ch,train81 as core,train80 as tr
from . import source74 as old,train83 as base,source91 as twin
from .registry import ar,save
ARMS=ch.ARMS
SEED=1112113442
LIMIT=162.
UPDATES=24576
CUTS=(512,2048,8192,16384,UPDATES)
STAGE="train117a"
CACHE="cross91a"
SIZE={k:(v+twin.SIZE[k])//2 for k,v in m.p.base.SIZE.items()}


corpus=m.corpus


def run(root,i,home,quick=False):
    global CUTS
    core.CUTS=CUTS
    configure()
    assert torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    start=clock("cuda")
    if quick:
        core.CUTS=CUTS=(64,128,256)
        store=home/m.anchor.ROOT/str(i)
        old=home/CACHE/str(i)
        chunks=[]
        for j in (0,13,24,43):
            x=ar.get(old/"choice.json")[j]
            y=ar.get(store/f"choice_{j}.json")
            chunks.append(m.chunk(j,old,store,x,y,"cuda"))
        train=valid=torch.cat(chunks)
    else:
        train=corpus(home,i,"field")
        valid=corpus(home,i,"choice")
    info=dict(slot=i,train=digest(train),valid=digest(valid),rows=[len(train),len(valid)])
    info["prepare"]=clock("cuda")-start
    print("source",i,info,flush=True)
    arms=ARMS
    for rate in ((1,)if quick else (1,0,2)):
        for k in range(len(arms)):
            arm=arms[(k+i+rate-1)%len(arms)]
            f=tr.make_path(root,i,arm,rate)
            if f.with_suffix(".json").exists():
                assert ar.get(f.with_suffix(".json"))["sha"]==ar.stamp(f.with_suffix(".pt"))
                continue
            purge()
            print("start",i,arm,rate,round(clock("cuda")-start,2),flush=True)
            net,stats,states=core.fit(arm,train,SEED+i,RATES[rate],
                          batch=64,limit=4. if quick else LIMIT,steps=CUTS[-1],factory=ch.make,loss_fn=m.loss)
            loss={}
            when=clock("cuda")
            for tag,state in states.items():
                net.load_state_dict(state,strict=True)
                if quick:
                    with torch.no_grad():
                        loss[str(tag)]=float(m.loss(net,valid[:512],0.))
                else:loss[str(tag)]=m.evaluate(net,valid)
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
    assert quick in (["quick"],[])
    run(Path(name),int(slot),Path(path),quick==["quick"])
