"""Source-only selection and paired multi-budget fitting schedule."""
from pathlib import Path
import io,time,random,sys
import torch
import numpy as np
from .budget import configure, purge, fit, report, digest, write_once, RATES, clock
from .archive import get,stamp,put
from .source import SEEDS, INDEX
from .adapt import balanced
from .simulation import generate
from .geometry import PRIMARY, CROSS

# SingleHead and Lift share all supervised computations when fitted
# with the same loss, so Lift here denotes their one common adaptation.
BASELINES=("Lift","EnergyOnly","NoProduct","GatedOdd","Position","Senseiver",
           "SHRED","MaskedFNO","FLRONet","Bridge","DeepHead","NoShrink")
CANDIDATES=("Relay","RelayEnergy","RelayWide","Transport","Flow","Reach")
ABLATIONS=("NoAlignment","NoExchange","RelayPlain","RelayNoOrder","RelayLast",
           "RelayUniform","RelayBlind","NoCarrier","IndependentHead","FixedWaves",
           "NoRotation","EndTransport","EqualTransport","BlindTransport",
           "FlowLast","FlowUniform","BlindFlow","NoCorrelation","NoModes",
           "NoOrder","Last","Uniform","NoCoords")
# One synthetic validation population, shared by every arm. No outcome from
# a target trajectory is available through this loader.
TUNESEEDS=(93687,95137)
COSTS=("fixed","time")
WEIGHT=.36


def studyseed(phase,slot):
    if phase=="fit":return SEEDS[slot]
    assert phase=="search"
    return TUNESEEDS[slot%len(TUNESEEDS)]


def source_mix(stage,shard,device="cuda",blocks=8,count=128):
    assert stage in (3,4,5,6,7,8,9,10)
    # 128 analytic-generator calls and 128 packets per independent simulation.
    num=generate(shard,stage,blocks,count,device)
    analytic=balanced(shard,blocks*count,device,stage=30+stage)
    assert num.shape==analytic.shape
    return torch.stack([num,analytic],1).reshape(-1,125).contiguous()


def make_shard(root,stage,slot,device="cuda",blocks=8,count=128):
    root.mkdir(parents=True,exist_ok=True)
    path=root/f"data_{stage}_{slot}_{blocks}_{count}.pt"
    meta=path.with_suffix(".json")
    if not meta.exists():
        begin=clock(device)
        pair=source_mix(stage,slot,device,blocks,count)
        h=digest(pair)
        seconds=clock(device)-begin
        b=io.BytesIO()
        torch.save(pair.cpu(),b)
        write_once(path,b.getvalue())
        report(meta,dict(size=len(pair),sha=h,file=stamp(path),stage=stage,slot=slot,
                         seconds=seconds,count=count,blocks=blocks))
    return meta


def read_shard(meta):
    doc=get(meta)
    f=meta.with_suffix(".pt")
    if doc["file"]!=stamp(f):raise ValueError(f)
    x=torch.load(f,weights_only=True,map_location="cpu")
    if x.shape!=(doc["size"],125)or digest(x)!=doc["sha"]:raise ValueError(f)
    assert torch.isfinite(x).all()
    return x


def bank(root,stage,devices=8,device="cuda",blocks=8,count=128):
    vals=[]
    for i in range(devices):
        path=root/f"data_{stage}_{i}_{blocks}_{count}.json"
        if not path.is_file():raise FileNotFoundError(path)
        vals.append(read_shard(path))
    return torch.cat(vals).to(device)


def selection(run,data,cap=128):
    # Per-generator scalar scores. Alternate data are interleaved by construction.
    # Equal weight to numerical/analytic; evaluate simultaneous spatial and full.
    with torch.no_grad():
        results=[]
        for rows in (data[0::2],data[1::2]):
            pred=torch.cat([run(t[:,:77])[:,0]for t in rows.split(cap)])
            y=rows[:,77:93]
            e=pred.double()-y
            y=y.double()
            def rms(z):
                return z.square().mean(1).sqrt().sum()
            def spatial(z):
                return rms(z-z.mean(1,True))
            results.append([float(spatial(e)/spatial(y)),float(rms(e)/rms(y))])
        assert np.isfinite(results).all()
        return results


def score(values):
    # One shared choice per method across clocks and simulator populations.
    a=np.asarray(values)
    return float((.8*a[...,0]+.2*a[...,1]).mean())


def snapshot(path,states):
    mem=io.BytesIO()
    torch.save({k:{n:q.detach().cpu()for n,q in v.items()}for k,v in states.items()},mem)
    write_once(path,mem.getvalue())
    return stamp(path)


def held_source(root,stage,device="cuda"):
    # 131,072 packets from 512 independent numerical fields and
    # 65,536 analytic draws. Used for learning-rate selection only.
    return bank(root,stage,devices=8,device=device,blocks=8,count=8)


def primary_rows(data):
    idx=torch.as_tensor([INDEX[l,0]for l in PRIMARY+(CROSS,)],device=data.device)
    # Take the same number from the two populations without requiring
    # that paired rows happen to contain particular geometries.
    rows=[x[torch.isin(x[:,75].long(),idx)]for x in (data[::2],data[1::2])]
    count=min(8192,*(len(x)for x in rows))
    rng=torch.Generator(device=data.device).manual_seed(532709)
    return torch.stack([x.index_select(0,torch.randperm(len(x),device=x.device,generator=rng)[:count])
                        for x in rows],1).flatten(0,1).contiguous()


def wait_for(path,timeout=7200):
    deadline=time.monotonic()+timeout
    while not path.is_file():
        if time.monotonic()>deadline:raise TimeoutError(path)
        time.sleep(3.)


def wait_lane(folder,slot):
    if folder is None:return
    deadline=time.monotonic()+10500
    p=folder/f"lane{slot}.log"
    while True:
        if p.exists():
            rows=p.read_text().splitlines()
            if f"end {slot}" in rows:return
            if any(q.startswith("Traceback (")for q in rows):
                print("previous stage incomplete",folder,slot,flush=True)
                return
        if time.monotonic()>deadline:raise TimeoutError(p)
        time.sleep(2.)


def compose(root,slot,stage,device="cuda",blocks=8,count=128):
    path=root/f"data_{stage}_{slot}_{blocks}_{count}.json"
    if path.exists():return
    print("source",slot,stage,blocks,count,flush=True)
    make_shard(root,stage,slot,device,blocks,count)


def candidates(setting):
    methods=setting["methods"]
    assert len(methods)==len(set(methods))
    assert set(methods).issubset(BASELINES+CANDIDATES+ABLATIONS)
    return methods


def search_schedule(methods,rerun=0):
    # Assign all three rates of a given method+seed pair to the same device.
    # Balance expensive spectral models across available GPUs by estimated time.
    work=[[]for _ in range(8)]
    load=[0.]*8
    cost={"FLRONet":6.9,"MaskedFNO":1.8,"Senseiver":1.45,"Position":1.35}
    for j,m in enumerate(sorted(methods,key=lambda x:-cost.get(x,1.))):
        for r in range(len(TUNESEEDS)):
            i=min((p for p in range(8)if p%2==r),key=lambda p:load[p])
            for lr in RATES:work[i].append([m,TUNESEEDS[r],lr])
            load[i]+=cost.get(m,1.)
    for i,x in enumerate(work):random.Random(50371+43*i+rerun).shuffle(x)
    return work


def fit_schedule(selected,slot):
    rows=[[m,SEEDS[slot],v["lr"]]for m,v in sorted(selected.items())]
    random.Random(50653+slot).shuffle(rows)
    return rows


SEARCH=BASELINES+CANDIDATES+("NoAlignment","NoExchange","NoCarrier","FixedWaves",
                            "RelayPlain","NoOrder","Last","Uniform","NoCoords","RelayNoOrder",
                            "RelayLast","RelayUniform","RelayBlind","NoCorrelation","NoRotation",
                            "IndependentHead")


def label(method,seed,lr):
    return f"{method}_{seed}_{round(lr*1000000)}"


def validate_record(x,m,r,l,limit,steps):
    s=x["stats"]
    test=dict(model=m,seed=r,lr=l,limit=limit,steps=steps,check=64,batch=128,ema=True,weight=WEIGHT)
    assert all(s[k]==v for k,v in test.items())
    assert s["used"]["fixed"][0]==steps and s["used"]["time"][1]<=limit
    assert s["used"]["time"][0]==max(n for n,t in s["history"]if t<=limit)
    assert s["used"]["fixed"]in s["history"]and s["used"]["time"]in s["history"]
    assert np.isfinite(s["final_loss"])


def seal_search(root,methods=SEARCH,save=True):
    records={}
    draws={}
    banks=set()
    validation=set()
    for m in methods:
        rates=[]
        for lr in RATES:
            obs=[]
            for r in TUNESEEDS:
                p=root/"search"/(label(m,r,lr)+".json")
                q=get(p)
                validate_record(q,m,r,lr,42.,6144)
                st=q["stats"]
                obs.append([q["metrics"][k]for k in COSTS])
                banks.add(q["training"])
                validation.add(q["validation"])
                draws.setdefault(r,set()).add(st["draw"])
            rates.append(score(obs))
        best=int(np.argmin(rates))
        records[m]=dict(lr=RATES[best],scores=rates,index=best)
    if len(banks)!=1 or len(validation)!=1 or any(len(s)!=1 for s in draws.values()):
        raise ValueError("mismatched tuning banks or draw streams")
    if save:put(root/"rates.json",records)
    return records


def prepare_data(root,slot):
    # Claim independent shards with exclusive local locks. Earlier
    # lanes may produce more than one shard before all eight are ready.
    import fcntl
    bankdir=root/"banks"
    bankdir.mkdir(exist_ok=True,parents=True)
    sets=((3,64),(4,8),(5,128),(6,16))
    for stage,n in sets:
        for step in range(8):
            i=(slot+step)%8
            with (bankdir/f"claim_{stage}_{i}.lock").open("a")as f:
                try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:continue
                compose(bankdir,i,stage,count=n)
    for stage,n in sets:
        for i in range(8):
            wait_for(bankdir/f"data_{stage}_{i}_8_{n}.json")


def compare(root,slot,methods=SEARCH,source=None):
    source=root if source is None else source
    training=bank(source/"banks",3,count=64)
    validation=primary_rows(held_source(source/"banks",4))
    bank_hash=digest(training)
    valid_hash=digest(validation)
    agenda=search_schedule(methods)[slot]
    logs=root/"search"
    logs.mkdir(parents=True,exist_ok=True)
    print("search",slot,len(agenda),bank_hash,valid_hash,flush=True)
    for m,r,lr in agenda:
        path=logs/(label(m,r,lr)+".json")
        if path.exists():
            x=get(path)
            assert x["training"]==bank_hash and x["validation"]==valid_hash
            validate_record(x,m,r,lr,42.,6144)
            continue
        purge()
        print("begin",slot,m,r,lr,flush=True)
        net,stats,states=fit(m,training,r,lr=lr,limit=42.,steps=6144,weight=WEIGHT)
        stats["gpu"]=torch.cuda.get_device_name()
        metrics={}
        a=clock("cuda")
        for k in COSTS:
            net.load_state_dict(states[k])
            metrics[k]=selection(net,validation,128 if m not in ("FLRONet","MaskedFNO")else 48)
        elapsed=clock("cuda")-a
        report(path,dict(stats=stats,slot=slot,metrics=metrics,evaluation=elapsed,
                         training=bank_hash,validation=valid_hash))
        print("done",slot,m,r,lr,flush=True)
        del states,net
    report(logs/f"finished{slot}.json",dict(count=len(agenda),slot=slot))


def pipeline(root,slot,methods):
    # Start a method immediately once all six search runs have been
    # stored and verified. Check the final choice against the global
    # manifest once all remaining methods are complete.
    agenda=sorted(methods)
    random.Random(50653+slot).shuffle(agenda)
    done={}
    deadline=time.monotonic()+28800.
    while agenda:
        for m in agenda:
            if all((root/"search"/(label(m,r,lr)+".json")).is_file()
                   for r in TUNESEEDS for lr in RATES):
                entry=seal_search(root,(m,),save=False)[m]
                done[m]=entry
                agenda.remove(m)
                yield m,SEEDS[slot],entry["lr"]
                break
        else:
            if time.monotonic()>deadline:raise TimeoutError(agenda)
            time.sleep(3.)
    if slot==0:seal_search(root,methods)
    wait_for(root/"rates.json")
    assert done==get(root/"rates.json")


def train(root,slot,methods,source=None):
    source=root if source is None else source
    pool=bank(source/"banks",5)
    code=digest(pool)
    dest=root/"models"
    dest.mkdir(parents=True,exist_ok=True)
    for m,r,lr in pipeline(root,slot,methods):
        f=dest/f"{m}_{slot}.json"
        state=f.with_suffix(".pt")
        if f.exists():
            x=get(f)
            assert x["training"]==code and x["file"]==stamp(state)
            validate_record(x,m,r,lr,135.,16384)
            continue
        purge()
        print("training",slot,m,r,lr,flush=True)
        net,stats,states=fit(m,pool,r,lr=lr,weight=WEIGHT)
        stats["gpu"]=torch.cuda.get_device_name()
        saved=snapshot(state,states)
        report(f,dict(stats=stats,training=code,slot=slot,file=saved))
        print("trained",slot,m,stats["used"],flush=True)
        del states,net


def run(root,slot,prior=None,stage="both"):
    configure()
    assert torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    assert stage in ("search","fit","both")
    candidates(dict(methods=SEARCH))
    wait_lane(prior,slot)
    prepare_data(root,slot)
    if stage!="fit":compare(root,slot)
    if stage!="search":train(root,slot,SEARCH)
    print("end",slot,flush=True)


if __name__=="__main__":
    run(Path(sys.argv[1]),int(sys.argv[2]),None if sys.argv[3]=="none"else Path(sys.argv[3]),
        sys.argv[4]if len(sys.argv)>4 else "both")
