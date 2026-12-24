"""One CPU thread, one source-balanced draw, one timed and one step-matched fit.

This module never reads deployment inputs or labels. Synchronized step
sampling is independent of the architecture. CPU accounting includes
all preprocessing after a common source fold has been read.
"""
from pathlib import Path
import gc,sys,os,math,time,json
import numpy as np
import torch
from observatory.h15 import fit as F,operator as op
from observatory.h15.source import norm,rms
from observatory.h22 import bank as B, compare as C, supply as S, broad,screen
from . import paths as R, historical as H, origin as O, dual as D, transport as T, target as G, witness as J, extension as X, decide as Z

THREADS=1
BATCH=64
FIXED=768
CAP=212.
WIDTH=112
DEPTH=3
LATENT=24
LR=.00165
EARLY=(64,256,512,FIXED)
NEURAL=("Witness","NoTrust","DualFrame","Origin","Parent","MuteRelay",
        "Sector","Accord","Crest","Sharing","Flow.Free","Flow.Joint",
        "Dispatch.NoLaw","Opening.Kinetic","Passage.Fixed","Full-pace-coherent","Aligned.Joint","Arrival.Fixed",
        "MLP","AdaptiveLinear","SHRED","DeepONet","FNO","UNet",
        "Extend","BreakChain","Rewire","NoAverage","NoHarmonic","Naked",
        "ResolvePath","FixedPath","InvertPath","SwitchPath","SamePath","BlindPath",
        "LostPath","FlatPath","RejectPath","RandomPath")
DEVELOP=("DualFrame","Origin","Backdrop","Parent","WeakDual","Primal","Accord","Sector")


def common(sim,root,mode):
    """Compact fold. Use the packed, corrected counterfactual sources."""
    names=B.geometry(mode)[1]
    d=dict(aux={})
    for fold,limit in (("fit",6144),("dev",192),("cal",192)):
        prior=B.rows(sim,fold)
        if fold=="fit":
            for j,q in enumerate(B.labels(sim,prior)):
                d["aux"][10+j]=torch.tensor(q[:limit].copy(),dtype=torch.float32)
        def get(a,limit):
            x=torch.tensor(a[:limit,names],dtype=torch.float32).contiguous()
            y=torch.tensor(a[:limit,124:140],dtype=torch.float32).contiguous()
            return x,y
        old=[get(a,limit)for a in prior]
        extra=[]
        for j,k in enumerate(screen.KINDS):
            raw=np.load(root/(fold+"."+k+".npy"),allow_pickle=False,mmap_mode="r")
            start=min(len(raw),[8192,8192,4096,5120][j] if fold=="fit"else limit)
            if start%4:raise ValueError("quartet")
            x,y=get(raw,start)
            if fold=="fit":
                dense=torch.tensor(raw[:start,140:].copy(),dtype=torch.float32)
                if not torch.equal(dense[:,B.CENTER],y):raise ValueError("dense labels")
                d["aux"][6+j]=dense
            extra.append((x,y))
        d[fold]=old[:6]+extra+old[6:]
    return d


def setup():
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    torch.set_flush_denormal(True)
    if int(os.environ.get("OMP_NUM_THREADS",0))!=1:raise ValueError("pin threads")
    if torch.get_num_threads()!=1:raise ValueError("torch threads")


def build(arm,mode,d):
    if arm in Z.RULES:
        model=Z.Decision(mode,d,arm,WIDTH,LATENT,DEPTH)
        return model,S.rows(d),lambda m,x,y:Z.loss(m,x,y,BATCH*10//16)
    if arm in X.RULES:
        model=X.Extend(mode,d,arm,WIDTH,LATENT,DEPTH)
        return model,S.rows(d),lambda m,x,y:X.loss(m,x,y,BATCH*10//16)
    if arm in J.RULES:
        model=J.Witness(mode,d,arm,WIDTH,LATENT,DEPTH)
        return model,S.rows(d),lambda m,x,y:J.loss(m,x,y,BATCH*10//16)
    if arm in G.RULES:
        model,cost=G.create(arm,mode,d,BATCH,WIDTH,LATENT,DEPTH)
        return model,G.train_rows(d),cost
    if arm in D.RULES+O.RULES+T.RULES:
        model,cost=R.register(arm,mode,d,WIDTH,LATENT,DEPTH,BATCH)
        return model,S.rows(d),cost
    if arm not in C.NEURAL:raise ValueError(arm)
    C.N=10*BATCH//16
    C.LINKS=6*BATCH//16
    C.CROSSED=BATCH//4
    m=C.build(arm,mode,d,WIDTH,LATENT,DEPTH)
    rows,loss=C.tasks(arm,d)
    if loss is None:
        def loss(model,x,y):
            if isinstance(model,op.Transport):return op.loss(model,x,y)
            return op.objective(model(x),y)
    return m,rows,loss


def bundle(rows):
    # Stable memory on a laptop. Normalize directly into a new contiguous
    # buffer rather than holding several copies of the 517-wide target.
    counts=[len(x) for x,_ in rows]
    z=torch.empty(sum(counts),75)
    y=torch.empty(sum(counts),rows[0][1].shape[1])
    shift=0
    for x,t in rows:
        v,s=norm(x)
        z[shift:shift+len(x)].copy_(v)
        torch.div(t,s,out=y[shift:shift+len(x)])
        shift+=len(x)
    return z,y,counts


def prepare(arm,mode,d,seed):
    F.seedall(seed)
    m,records,loss=build(arm,mode,d)
    z,y,counts=bundle(records)
    parameters=[p for p in m.parameters()if p.requires_grad]
    opt=torch.optim.AdamW(parameters,lr=LR,weight_decay=.001)
    gen=torch.Generator().manual_seed(491+seed)
    updater=getattr(m,"update_teacher",None)
    def step():
        ids=S.draw(counts,BATCH,gen,S.NPAIRED)
        opt.zero_grad(set_to_none=True)
        cost=loss(m,z.index_select(0,ids),y.index_select(0,ids))
        cost.backward()
        torch.nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True)
        opt.step()
        if updater is not None:updater()
        return float(cost.detach())
    @torch.no_grad()
    def test():
        m.eval()
        x,y=zip(*d["dev"])
        powers=[rms(v).mean().item() for v in y]
        z,s=norm(torch.cat(x))
        p=F.evaluate(m,z,96)*s
        scores=[rms(t-h).mean().item()/b for h,t,b in zip(p.split(list(map(len,x))),y,powers)]
        m.train()
        if not np.isfinite(scores).all():raise ValueError("validation")
        return scores
    return m,step,opt,test


def fit(arm,mode,d,seed,cap=CAP,fixed=FIXED,limit=999999,smoke=False):
    gc.collect()
    # Wall clock is recorded separately for concurrent system load.
    w0=time.perf_counter()
    start=time.process_time()
    elapsed=lambda:time.process_time()-start
    process=time.thread_time()
    m,step,opt,test=prepare(arm,mode,d,seed)
    warm=elapsed()
    i=0
    best=float("inf")
    checks=[]
    saved=early=None
    first=None
    lr=LR
    speed=.15
    last=elapsed()
    goal=cap-.25
    block=4 if smoke else 16
    cadence=cap*.105
    while i<limit and (i<fixed or elapsed()+speed*block<goal):
        if i>=fixed:
            progress=min(1.,max(0.,(elapsed()-first)/max(.001,goal-first)))
            lr=LR*(.12+.44*(1.+math.cos(math.pi*progress)))
            for g in opt.param_groups:g["lr"]=lr
        mark=elapsed()
        for _ in range(block):value=step()
        i+=block
        speed=(elapsed()-mark)/block
        if not math.isfinite(value):raise ValueError(("training",i))
        if i in EARLY or i==fixed or i>=limit or i>fixed and (
                elapsed()-last>cadence or elapsed()+speed*block*2>=goal-.35):
            scores=test()
            loss=float(np.mean(scores))
            state=F.state(m) if loss<best or i==fixed else None
            now=elapsed()
            if now<=cap:
                checks.append([i,now,loss,scores])
                if loss<best:
                    choice=i
                    best=loss
                    saved=state
                if i==fixed:
                    early=state
                    first=now
                last=now
            elif i<=fixed:raise RuntimeError(("fixed budget",arm,mode,i,now,cap))
    if saved is None or early is None:raise RuntimeError("incomplete")
    m.load_state_dict(saved)
    m.eval()
    return m,early,dict(arm=arm,mode=mode,seed=seed,seconds=elapsed(),elapsed=time.perf_counter()-w0,
                        thread=time.thread_time()-process,warm=warm,checks=checks,best=best,
                        chosen=choice,step=i,cap=cap,lr=LR,batch=BATCH,fixed=fixed,
                        params=sum(p.numel()for p in m.parameters()if p.requires_grad))


def smoke(sim,root,mode,arms,steps):
    setup()
    d=common(sim,root,mode)
    print("fold",*[list(len(x)for x,_ in d[f])for f in ("fit","dev","cal")],flush=True)
    for arm in arms:
        if arm=="classic":
            for key in C.M.ANALYTIC:
                begin=time.thread_time()
                ans=C.H.methods(mode,d,d["cal"][7][0][:86],key)
                if any(v.shape!=(86,16)or not v.isfinite().all()for v in ans.values()):raise ValueError(key)
                print(mode,key,round(time.thread_time()-begin,3),flush=True)
                del ans
        else:
            m,early,r=fit(arm,mode,d,346219,600.,steps,steps,True)
            t=r["seconds"]
            print(mode,arm,r["params"],steps,round(t,2),round(r["elapsed"],2),round(r["warm"],2),
                    round(r["best"],3),flush=True)
            del m,early


if __name__=="__main__":
    names=NEURAL if sys.argv[4]=="all"else sys.argv[4].split(",")
    smoke(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],names,int(sys.argv[5]))
