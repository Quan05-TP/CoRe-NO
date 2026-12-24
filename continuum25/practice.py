"""Eight-shard screening on strictly historical and simulation data.

All models see the same training tuples. Graph replay uses pre-drawn
tuple identifiers, with no stochastic layers. The graph therefore
contains no random draws. Recreating the graph does not choose a new
minibatch or change the learning-rate schedule.
"""
from pathlib import Path
import time,math,json,sys,hashlib
import numpy as np
import torch
from . import channels as C,intake as I

ARMS=("Coherent","Dense","Independent","NoMix","NoPhase","Scramble","Reverse","Ordinary")
DATA="6128dd6a5af593ec3c79d97ec1de65c7c99099911f240b6f10bc5a42825e8453"
DRAWS=96
DEV_STEPS=16384
SCAN=(512,2048,4096,8192,12288,16384)


def read(bank,ids,start,n,device):
    data=[]
    meta={}
    for family in I.FAMILIES:
        table,digest=I.subset(bank,family,n,start,ids,print)
        meta[family]=[list(table.shape),digest]
        data.append(torch.from_numpy(table).to(device))
        del table
    return data,meta


def feed(z):
    raw=z.flatten(0,1)
    return C.prepare(raw[:,:75]),raw[:,75:]*40.


def devcases(where,ids,device):
    with np.load(where/"history.npz",allow_pickle=False)as u:
        z=u["v"]
        if I.tag(z)!=DATA:
            raise ValueError("dev identity")
        x,t=z[:,ids],z[:,-16:]
        return C.prepare(torch.as_tensor(x,device=device)),torch.as_tensor(t,device=device)


def rmse(p,y):
    return (p-y).square().mean(-1).sqrt()


def reduce(p,y):
    return 100.*(1.-rmse(p,y).mean()/rmse(0.,y).mean())


def gain(p,y):
    return 100.*(1.-(p-y).square().mean()/y.square().mean())


@torch.no_grad()
def evaluate(model,dev,internal):
    x,y=dev
    a=[]
    q=[]
    for v in x.split(1024):
        b,r=model(v)
        q.append(r)
        a.append(b.index_select(-1,model.core)/40.)
    p=torch.cat(a)
    prob=torch.cat(q)[:,0].sigmoid()
    hit=rmse(p,y)<rmse(0.,y)
    scores={}
    l=0
    for k,n in zip(("Layer","Gauss","Plate","Pulse"),(128,128,840,1280)):
        sl=slice(l,l+n)
        scores[k]=reduce(p[sl],y[sl])
        scores[k+"Brier"]=(prob[sl]-hit[sl].float()).square().mean()
        l+=n
    def change(z):
        return z[1097::2]-z[1096::2]
    scores["PulseSign"]=gain(change(p),change(y))
    for k,(xx,yy)in zip(I.FAMILIES,internal):
        z=torch.cat([model(v)[0]for v in xx.split(1024)])
        u=yy.index_select(1,model.core)
        v=z.index_select(1,model.core)
        scores[k]=reduce(v,u)
        a,b=map(C.contrast,(v,u))
        for j in (1,2,3):
            scores[k+str(j)]=gain(a[:,j],b[:,j])
    result={k:float(v)for k,v in scores.items()}
    if not np.isfinite(list(result.values())).all():
        raise ArithmeticError("invalid development metric")
    return result


def sampler(data,n,batch,seed,device):
    g=torch.Generator(device=device).manual_seed(seed)
    return torch.stack([torch.randint(len(y),(n,batch),generator=g,device=device)for y in data],1)


def network(arm):
    return (C.Direct if arm=="Dense"else C.Transfer)(arm)


def train(data,dev,internal,arm,seed,steps=DEV_STEPS,batch=DRAWS,device="cuda",
          graph=True,scan=SCAN,on_check=None,lr=.00047,stream=None):
    if graph and stream is None and device!="cpu":
        from .stream import fit
        return fit(data,dev,internal,arm,seed,steps,batch,device,graph=graph,
                   scan=scan,on_check=on_check,lr=lr)
    if steps<16 or (device=="cpu"and graph):
        raise ValueError("training configuration")
    torch.manual_seed(seed)
    ids=sampler(data,steps,batch,seed*7+6,device)
    fixed=torch.empty_like(ids[0])
    model=network(arm).to(device)
    adam=torch.optim.AdamW(model.parameters(),lr=lr,betas=(.9,.98),weight_decay=.013,
                          capturable=graph,fused=device!="cpu")
    pair=arm!="Ordinary"
    def update():
        adam.zero_grad(set_to_none=True)
        batch=torch.cat([q.index_select(0,j)for q,j in zip(data,fixed.unbind())],0)
        x,y=feed(batch)
        p,v=model(x)
        obj=C.objective(p,y,v,model,pair=pair)
        obj.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.8)
        adam.step()
        return obj

    def sync():
        if device!="cpu":
            torch.cuda.synchronize()
    sync()
    started=time.monotonic()
    report=[]
    for i in range(steps):
        fixed.copy_(ids[i])
        if i==12 and graph:
            graph_handle=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph_handle,stream=stream):
                val=update()
        if i<12 or not graph:
            val=update()
        else:
            graph_handle.replay()
        if i+1 in scan:
            sync()
            tick=time.monotonic()-started
            score=evaluate(model,dev,internal)
            sync()
            cpu=time.monotonic()-started
            step=float(next(iter(adam.state.values()))["step"])
            loss=float(val)
            if not np.isfinite(loss)or step!=i+1:
                raise ArithmeticError(("training step",step,i+1,loss))
            row=dict(steps=i+1,loss=loss,tick=tick,elapsed=cpu,score=score)
            report.append(row)
            if on_check is not None:
                on_check(row,model)
            print("check",arm,seed,i+1,round(cpu,2),*[round(score[k],3)
                    for k in ("Layer","Gauss","Plate","Pulse","PulseSign")],flush=True)
    return model,report

def publish(path,z):
    raw=(json.dumps(z,sort_keys=True,allow_nan=False,indent=1)+"\n").encode()
    tmp=path.with_suffix(".pending")
    tmp.write_bytes(raw)
    tmp.replace(path)


def screen(home,source,slot,graph=True):
    if slot not in range(8)or not torch.cuda.is_available():
        raise ValueError("worker")
    limit=224
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    gpu=torch.cuda.get_device_name()
    code=hashlib.sha256((source/"pins.sha256").read_bytes()).hexdigest()
    dest=home/("practice_"+code[:10])
    dest.mkdir(parents=True,exist_ok=True)
    print("start",slot,gpu,torch.__version__,code,flush=True)
    bank=home/"bank"
    # Start the 8 layouts on different cards. Each card uses all
    # simulation families, with one common training draw sequence.
    mode=("Twelve","Thermal1Now","Cover","Shift","Pair","All","Greedy","Event")[slot]
    ids=I.arrays()[mode]
    t=time.monotonic()
    data,meta=read(bank,ids,0,limit,"cuda")
    held,proof=read(bank,ids,224,4,"cuda")
    v=[feed(t)for t in held]
    dev=devcases(source,ids,"cuda")
    print("inputs",mode,round(time.monotonic()-t,1),torch.cuda.memory_allocated(),flush=True)
    for run in range(3):
        seed=282993+run*952647
        for a in range(len(ARMS)):
            arm=ARMS[(a+run*3)%len(ARMS)]
            f=dest/f"{mode}_{run}_{arm}.json"
            if f.exists():
                z=json.loads(f.read_bytes())
                if z["code"]!=code or z["meta"]!=meta or z["proof"]!=proof:
                    raise ValueError("mismatch")
                continue
            print("begin",mode,seed,arm,flush=True)
            model,r=train(data,dev,v,arm,seed,graph=graph)
            z=dict(code=code,meta=meta,proof=proof,mode=mode,arm=arm,seed=seed,
                   version=str(torch.__version__),graph=graph,device=gpu,
                   parameters=sum(p.numel()for p in model.parameters()),history=r)
            publish(f,z)
            del model
    print("screen complete",slot,mode,flush=True)


def synthetic():
    torch.set_num_threads(1)
    C.fit_test()
    torch.manual_seed(87141)
    z=[torch.rand(24,4,235)*.2 for _ in range(3)]
    a=torch.randn(2376,75)*.15
    d=(C.prepare(a),torch.randn(2376,16)*.02)
    v=[feed(t)for t in z]
    for arm in ("Coherent","Dense"):
        model,h=train(z,d,v,arm,3487,24,3,"cpu",False,(12,24))
        test=train(z,d,v,arm,3487,24,3,"cpu",False,(24,))[0]
        for k,p in model.state_dict().items():
            torch.testing.assert_close(p,test.state_dict()[k],rtol=0.,atol=0.)
        assert len(h)==2
    print("test ok",flush=True)


if __name__=="__main__":
    if sys.argv[1]=="test":
        synthetic()
    else:
        screen(Path(sys.argv[1]),Path(__file__).resolve().parents[1],int(sys.argv[2]),
               graph="eager"not in sys.argv)
