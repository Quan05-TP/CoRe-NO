"""Matched synthetic fields. A Gaussian observation kernel precedes sampling.

The same random field, centers, times, metadata, noise draws and physical
coordinates enter each arm. Smooth the central targets and exterior scene
together. No tuning or selection uses a hidden evaluation panel here.
"""
from pathlib import Path
import sys,random,time
import numpy as np
import torch
from . import simulation as sim
from .schedule import read_shard,snapshot,bank
from .archive import get,put,stamp,write
import io
from .budget import configure,digest,fit,purge
from .scale_repeat import SOURCE,SEEDS,d,w
from .geometry import GAPS,PRIMARY,DEV,LONG,ACTIVE

ARMS=("native","mixed","smooth")
READERS=("Wavelength","NoProductFocus","RelayPlain","HalfWeight")


def blurred(x,sigma):
    h=x.shape[-1]
    assert x.shape[-2]==h
    k=torch.fft.fftfreq(h,device=x.device)*2*np.pi
    power=k[None,:1+h//2].square()+k[:,None].square()
    decay=torch.exp(-.5*power*sigma[:,None,None,None].square())
    return torch.fft.irfft2(torch.fft.rfft2(x)*decay,s=(h,h))


def matched(x,rng,seed,slot,i):
    n=len(x)
    sigma=torch.linspace(2.,7.,n,device=x.device)
    perm=torch.randperm(n,device=x.device,generator=torch.Generator(device=x.device).manual_seed(seed+729))
    sigma=sigma[perm]
    smooth=blurred(x,sigma)
    y=[]
    for j in range(16):
        if j<6:l=PRIMARY[(i*6+slot*5+j)%12]
        elif j<9:l=LONG[(i*2+slot+j)%6]
        elif j<12:l=rng.choice(DEV)
        else:l=ACTIVE[(i*2+j+slot)%6]
        y.append(torch.stack([sim.observe(v,l,8,seed+j+1,j>=12) for v in (x,smooth)],1))
    return torch.cat(y)


def path(root,i):
    return root/"banks"/f"data_10_{i}_8_32.json"


@torch.no_grad()
def build(root,device="cuda"):
    for i in range(8):
        p=path(root,i)
        if not p.exists():d.make_shard(p.parent,10,i,device=device,blocks=8,count=32)
        data=read_shard(p)
        f=root/"filtered"/p.name
        if not f.exists():
            begin=time.perf_counter()
            pieces=[sim.chunk(i,10,j,count=32,device=device,transform=matched).cpu() for j in range(8)]
            both=torch.cat(pieces)
            ref=both[:,0].contiguous()
            assert torch.equal(ref,data[::2]),(i,(ref-data[::2]).abs().max())
            alt=both[:,1].contiguous()
            assert torch.equal(alt[:,75:77],ref[:,75:77]) and torch.isfinite(alt).all()
            buf=io.BytesIO()
            torch.save(alt,buf)
            write(f.with_suffix(".pt"),buf.getvalue())
            h=stamp(f.with_suffix(".pt"))
            print(i,"matched",len(alt),round(time.perf_counter()-begin,2),flush=True)
            put(f,dict(file=h,sha=digest(alt),size=len(alt),parent=stamp(p),shard=i))
        assert get(f)["parent"]==stamp(p)
        read_shard(f)


def data(root,k,device="cuda"):
    assert k in ARMS
    raw=bank(root/"banks",10,device=device,count=32)
    assert digest(raw)==SOURCE
    if k!="native":
        for i in range(8):
            p=root/"filtered"/path(root,i).name
            assert get(p)["parent"]==stamp(path(root,i))
            alt=read_shard(p).to(device)
            q=raw[i*65536:(i+1)*65536:2]
            assert torch.equal(q[:,75:77],alt[:,75:77])
            if k=="smooth":q.copy_(alt)
            else:
                # Rows repeat all centers within the same realization.
                # Split over positions rather than switching simulators.
                ix=torch.arange(len(q),device=q.device)%8<4
                q[ix]=alt[ix]
    return raw


def run(root,cut,seeds):
    configure()
    torch.cuda.set_per_process_memory_fraction(.39)
    build(root)
    # Same device and stream of training examples within every seed.
    names=list(READERS)
    for seed in seeds:
        agenda=list(ARMS[1:])
        r=random.Random(765811+seed)
        r.shuffle(agenda)
        for k in agenda:
            batch=data(root,k)
            sha=digest(batch)
            states0=get(root/"replicate"/f"waves{seed}.json")
            assert states0["design"][0]==SOURCE
            out=root/k
            out.mkdir(exist_ok=True)
            names=list(READERS)
            r.shuffle(names)
            print("scale",k,seed,sha,names,flush=True)
            warm=fit("Lift",batch,610833,limit=8.,steps=128)
            del warm
            for name in names:
                purge()
                path=out/f"{name}{seed}.json"
                state=path.with_suffix(".pt")
                if not path.exists():
                    net,s,states=fit(name,batch,seed,limit=50.,steps=8192,lr=.00054,batch=128,factory=w.build)
                    h=snapshot(state,states)
                    put(path,dict(file=h,stats=s,training=sha))
                    del net,states
                doc=get(path)
                assert doc["training"]==sha and stamp(state)==doc["file"]
                assert doc["stats"]["draw"]==states0["design"][3]
            del batch
            dst=out/f"waves{seed}.json"
            if not dst.exists():put(dst,d.evaluate(out,seed,names,cut,w.build))
            print("scored",k,seed,flush=True)


def export(root,dest):
    from .span_score import rows
    table=[]
    evidence={}
    for k in ARMS:
        source=set()
        ledger=[]
        base=root/("replicate"if k=="native"else k)
        for seed in SEEDS:
            path=base/f"waves{seed}.json"
            r=get(path)
            assert r["seed"]==seed and r["inputs"]==d.REF
            source.add(r["design"][0])
            assert r["design"][1:]==get(root/"replicate"/f"waves{seed}.json")["design"][1:]
            entry=dict(seed=seed,score=stamp(path),draw=r["design"][3],weights={})
            for model in READERS:
                before=base/f"{model}{seed}.pt"
                proof=get(before.with_suffix(".json"))
                h=stamp(before)
                assert proof["file"]==h and proof["training"]==r["design"][0]
                assert proof["stats"]["draw"]==r["design"][3]
                entry["weights"][model]=h
                for t in ("time","fixed"):
                    u,s=proof["stats"]["used"][t]
                    for p in d.PANELS:
                        for g in ("0","4","8","14"):
                            table.append(dict(arm=k,method=model,clock=t,seed=seed,panel=p,gap=int(g),
                                          updates=u,seconds=s,**r["rows"][model][t][p][g]))
            ledger.append(entry)
        assert len(source)==1
        evidence[k]=dict(data=source.pop(),seeds=ledger)
    rows(dest/"matched.csv",table)
    put(dest/"matched.json",dict(cut=d.REF,runs=evidence))


if __name__=="__main__":
    loc=Path(sys.argv[2])
    if sys.argv[1]=="train":run(loc,Path(sys.argv[3]),SEEDS)
    elif sys.argv[1]=="export":export(loc,Path(sys.argv[3]))
    else:raise ValueError(sys.argv[1])
