"""H265. Full-history equal-budget training with validation checkpoints.

For every slot, method, clock and checkpoint save the actual training
cost, selected epoch, model weights and validation score. Use the same
12,288 training trajectories plus 1,024 development trajectories, never
calibration or reserved labels. Reinitialize all arms from the same seed.
"""
import torch,numpy as np,sys,time,math
from pathlib import Path
from . import features261 as f,model262 as n,network265 as netref
from .registry import ar,table,save
from .report69 import archive
STAGE="direct265a"
LOCK="0d9b5c0e79fc078255bf66eaf58cc8eac7f1123b5ecfaed008e0890faaab3a8b"
METHODS=netref.METHODS
CLOCKS=("fixed","time")
BUDGET=34.
STEPS=2048
MILES=(.0625,.125,.25,.5,.75,1.)
SEED=2648343


def file(root,i,key,clk):return root/f"model_{i}_{key}_{clk}.npz"


def development(home):
    doc=f.a.f.p.z.load(home/f.STAGE,LOCK)
    assert tuple(doc["names"])==f.NAMES
    learn=n.frames(home,range(24),doc=doc)
    valid=n.frames(home,range(24,26),doc=doc)
    norm=n.normalize(learn)
    train=netref.convert(learn,norm,True)
    val=netref.convert(valid,norm)
    return train,netref.dimensions(learn),valid,val,norm


def state(net):
    return {k:v.cpu().numpy()for k,v in net.state_dict().items()}


def load(root,i,clk,key,doc):
    name=file(root,i,key,clk)
    data,meta=f.a.f.p.z.checked(name,doc["files"][name.name])
    assert meta["slot"]==i and meta["method"]==key and meta["clock"]==clk
    model=netref.Model(key,*meta["dims"])
    model.load_state_dict({k:torch.as_tensor(v)for k,v in data.items()})
    return model.cuda().eval()


def normread(root,doc):
    v=ar.load(root/"norm.npz",doc["norm"])
    cast=lambda k:torch.as_tensor(v[k],device="cuda")
    return {k:(cast("m"+k),cast("s"+k))for k in ("x","g","r")}


def normhash(stats):
    v={a+k:t[i].cpu().numpy()for k,t in stats.items()for i,a in enumerate("ms")}
    return v,ar.sha(b"".join(v[k].tobytes()for k in sorted(v)))


@torch.no_grad()
def evaluate(net,key,dev,valid):
    z=netref.infer(net,valid)
    y=dev["y"]
    err=(z.double()*dev["scale"][:,None]-y).norm(dim=1)
    value=err.view(8,-1).sum(1)/y.norm(dim=1).view(8,-1).sum(1)
    assert value.isfinite().all()
    return float(value.mean()),[float(v)for v in value]


def fit(key,clk,train,dims,dev,valid,seed):
    torch.manual_seed(seed)
    net=netref.Model(key,*dims).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.015,fused=True)
    stream=torch.Generator(device="cuda").manual_seed(712459+seed)
    sample=torch.randint(len(train[0]),(32768,n.BATCH),generator=stream,device="cuda")
    progress=[]
    best=None
    stamp=n.ticks()
    mark=stamp
    used=0.
    max_steps=STEPS if clk=="fixed"else len(sample)
    for j in range(max_steps):
        if j%8==0:
            if clk=="fixed":r=j/STEPS
            else:r=min(1.,(used+n.ticks()-mark)/BUDGET)
            opt.param_groups[0]["lr"]=.00016+.00134*math.cos(math.pi*.5*r)**2
        ix=sample[j]
        r,g,raw,coef,y,band=[v[ix]for v in train]
        opt.zero_grad(set_to_none=True)
        out=net(r,g,raw,coef)
        loss=netref.objective(out,y,band)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
        opt.step()
        steps=j+1
        if steps%8:continue
        now=n.ticks()
        amount=used+now-mark
        frac=steps/STEPS if clk=="fixed"else amount/BUDGET
        if frac>=MILES[len(progress)]:
            used=amount
            value,parts=evaluate(net.eval(),key,dev,valid)
            progress.append(dict(steps=steps,seconds=used,valid=value,groups=parts,loss=float(loss)))
            if best is None or value<progress[best]["valid"]:
                best=len(progress)-1
                take=state(net)
            if len(progress)==len(MILES):break
            net.train()
            mark=n.ticks()
    wall=n.ticks()-stamp
    assert len(progress)==len(MILES)and torch.isfinite(loss)and best is not None
    return take,dict(seconds=used,wall=wall,steps=steps,selection=best,chosen=progress[best]["steps"],
         valid=progress[best]["valid"],params=sum(v.numel()for v in net.parameters()),curve=progress)


def run(root,home,i):
    torch.backends.cuda.matmul.allow_tf32=False
    f.a.d.b.timecheck()
    # Avoid injecting any activity into the time-limited comparison.
    for _ in range(3000):
        dirs=("fit264a",)
        if all((home/k/f"log{i}.log").read_text().rstrip().splitlines()[-1].startswith("end ")for k in dirs):break
        time.sleep(2.)
    else:raise TimeoutError("GPU still assigned to previous stage")
    train,dims,dev,valid,stats=development(home)
    v,h=normhash(stats)
    if i==0:
        path=root/"norm.npz"
        if not path.exists():save(path,**v)
        else:
            old=ar.load(path,ar.stamp(path))
            for key in v:assert np.array_equal(v[key],old[key])
    print("ready",i,dims,len(train[0]),h,flush=True)
    for key in METHODS:
        # Initialize kernel and gradient implementations before timing.
        net=netref.Model(key,*dims).cuda()
        for _ in range(8):
            args=[a[:n.BATCH]for a in train]
            net.zero_grad(set_to_none=True)
            loss=netref.objective(net(*args[:4]),*args[-2:])
            loss.backward()
        assert torch.isfinite(loss)
        print("ready",key,round(float(loss),6),flush=True)
        del net,args,loss
    for clk in CLOCKS:
        a=(i*3+(5 if clk=="time"else 0))%len(METHODS)
        ordered=METHODS[a:]+METHODS[:a]
        if i%2:ordered=ordered[::-1]
        for key in ordered:
            name=file(root,i,key,clk)
            tag=name.with_suffix(".json")
            if tag.exists():
                assert ar.get(tag)["sha"]==ar.stamp(name)
                continue
            seed=SEED+98257*i
            take,meta=fit(key,clk,train,dims,dev,valid,seed)
            sha=save(name,**take)
            ar.put(tag,dict(method=key,slot=i,clock=clk,seed=seed,sha=sha,norm=h,dims=dims,input=LOCK,**meta))
            print(key,i,clk,meta["steps"],round(meta["seconds"],2),meta["chosen"],round(meta["valid"],6),flush=True)
    print("end",i,flush=True)


def seal(root,home):
    rows=[]
    entries={}
    track=[]
    norms=set()
    for i in range(8):
        for clk in CLOCKS:
            for key in METHODS:
                name=file(root,i,key,clk)
                tag=name.with_suffix(".json")
                r=ar.get(tag)
                assert (r["slot"],r["clock"],r["method"],r["seed"],r["input"])==(i,clk,key,SEED+98257*i,LOCK)
                norms.add(r["norm"])
                assert ar.stamp(name)==r["sha"]
                if clk=="fixed":assert r["steps"]==STEPS
                else:assert r["seconds"]>=BUDGET
                entries[name.name]=dict(sha=r["sha"],metadata=ar.stamp(tag))
                rows.append({k:r[k]for k in ("slot","clock","method","seed","steps","seconds","wall","selection","chosen","valid","params")})
                for j,rec in enumerate(r["curve"]):
                    track.append(dict(slot=i,clock=clk,method=key,point=j,steps=rec["steps"],seconds=rec["seconds"],
                        development=rec["valid"],train_loss=rec["loss"],**dict(zip(f.a.data.GROUPS,rec["groups"]))))
    assert len(norms)==1 and len(set(v["params"]for v in rows))==len(METHODS)
    table(root/"timing.csv",rows)
    table(root/"learning.csv",track)
    ar.put(root/"sealed.json",dict(files=entries,norm=ar.stamp(root/"norm.npz"),input=LOCK,
                methods=METHODS,clocks=CLOCKS,timing=ar.stamp(root/"timing.csv"),curve=ar.stamp(root/"learning.csv")))
    for key in METHODS:
        print(key,*[round(np.mean([v["valid"]for v in rows if v["clock"]==c and v["method"]==key]),6)for c in CLOCKS])
    print("max timed",max(v["seconds"]for v in rows if v["clock"]=="time"))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["sealed.json","timing.csv","learning.csv"],"pack265_")


if __name__=="__main__":
    folder,home,i=sys.argv[1:]
    assert folder==STAGE
    if i=="summary":seal(Path(folder),Path(home))
    else:run(Path(folder),Path(home),int(i))
