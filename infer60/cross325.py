"""H325. Cross law, geometry, source class and forward mismatch.

Generate new trajectories without touching the release. Use arbitrary
clock permutations. Compare the same response bank on new signed deep
changes. Public label files never used here.
"""
import numpy as np,torch,sys
from pathlib import Path
from . import transfer324 as s
from .registry import ar,save,table
from .report69 import archive
u,t,s0,b,e,a,p,D=s.u,s.t,s.u.r.s,s.b,s.e,s.a,s.p,s.D
STAGE="cross325a"
JOBS=e.ctrl.JOBS
COND=("Reference","Omitted","Approximate","Drift","Broad")
N=96


def generate(mesh,config,k,kind,law,ic,seed):
    wave=int(law=="wave")
    g=torch.Generator(device="cuda").manual_seed(seed)
    ref=mesh[0]
    ids=a.columns(ic,16 if ic=="diagonal"else 10,"cuda")
    rand=lambda *sizes:torch.rand(*sizes,generator=g,dtype=D,device="cuda")
    beta=ref["rate"].new_zeros(N,168)
    beta[:,ids]=(rand(N,len(ids))*2.-1.)/torch.arange(1,len(ids)+1,device="cuda").double().pow(.35)
    age=rand(N,6).argsort(1)[:,:2]+13
    rate=ref["rate"].new_full((N,),.01 if wave else .0001)
    if kind=="Broad":rate*=.25*(6.**rand(N))
    init=beta@ref["initial"].T
    if kind=="Approximate":
        Y,_=s0.simulate(config,beta,wave,float(rate[0]),"bicg"if wave else "cg",7.e-6,rate*0.)
    else:
        z=mesh[1]if kind=="Omitted"else ref
        rule=("mid5"if wave else "step3")if kind in ("Broad","Omitted")else("step5"if wave else "step2")
        time=torch.arange(1.,18.,device=rate.device,dtype=D)[None].expand(N,-1)
        F=p.evolve(z["rate"],rate,wave,rule,time)
        if kind=="Drift":
            lam=z["rate"]
            diff=(lam/(lam+600.)).sqrt()
            perturb=(rand(N)*2.-1.)*.0006
            F=F*(time[:,:,None]*diff[None,None]*perturb[:,None,None]).exp()
        Y=((beta@z["coeff"].T)[:,None]*F)@z["projection"].T
    seq=torch.cat([init[:,None],init[:,None],Y],1).float().double()
    h=torch.cat([seq[:,0,:36],seq[:,1:11,:388].flatten(1)],1)
    i=torch.arange(len(h),device=h.device)[:,None]
    q=torch.cat([seq[i,age-2,388:397],seq[i,age-1,388:421],seq[i,age,388:421]],2)
    y=seq[i,age,421:]-seq[i,age-1,421:]
    return h,q,y,age,rate


def profile(mesh,k,h,q):
    z=mesh[0]
    c,state,mode=a.first(h,z)
    keep=torch.arange(388,device=c.device)%4!=2
    info,raw=a.sweep(z,h,c,state,keep)
    aux=h.new_zeros((len(h),4*len(p.RULES),2,len(p.FIELDS)))
    for law in (0,1):
        ix=torch.where(info[:,9]==law)[0]
        if not len(ix):continue
        for rule in t.RULES:
            j=p.RULES.index(rule)
            val=p.evaluate(k,z,h[ix],q[ix],c[ix],raw[ix],rule,law)[0]
            aux[ix,j*4:j*4+4]=val
    ctx,choice=t.profile(aux,"robust")
    return c,info,aux,ctx,choice


def solver(mesh,config,k,h,c,info,aux):
    z=mesh[0]
    law,rate,edge,valid=u.r.regime(z,k,aux,h,c,info)
    base=h.new_zeros(len(h),17,437)
    d=h.new_zeros(len(h),17,437,len(u.CORES),dtype=torch.float)
    keys=torch.stack([law.double(),rate],1)
    for key in keys[valid].unique(dim=0):
        ix=torch.where(valid&(keys==key).all(-1))[0]
        wl=int(key[0])
        co=c[ix]@z["coeff"].T+edge[ix,None]*(c[ix]@z["edge"].T)
        base[ix]=p.forward(z,co,wl,rate[ix],rate[ix]*0.,"step5"if wl else "step2",
                  torch.arange(2.,19.,device=h.device,dtype=D),slice(None))
        for j,tag in enumerate(u.CORES):
            kd,n=tag.split("_")
            if kd=="fixed":y,_=s0.r.integrate(config,c[ix],wl,float(key[1]),"plain",int(n),edge[ix])
            else:y,_=s0.simulate(config,c[ix],wl,float(key[1]),kd,float(n),edge[ix])
            d[ix,:,:,j]=(y-base[ix]).float()
    return base,d,valid

def infer(mesh,config,k,h,q,predictor=s.predict):
    c,info,aux,ctx,choice=profile(mesh,k,h,q)
    base,d,valid=solver(mesh,config,k,h,c,info,aux)
    values=[];idx=[]
    for law in (0,1):
        for rule in t.RULES:
            active=torch.where((ctx[:,1]==law)&(choice//4==p.RULES.index(rule)))[0]
            if not len(active):continue
            for ix in active.split(32):
                result=predictor(h[ix],q[ix],k,mesh,ctx[ix],rule,law,c[ix],base[ix],d[ix],valid[ix])
                values.append(result)
                idx.append(ix)
    order=torch.cat(idx).argsort()
    assert len(order)==len(h)
    return [torch.cat(q)[order]for q in zip(*values)],info[:,9],valid


@torch.no_grad()
def run(root,home,i):
    k,ic,law=JOBS[i]
    torch.backends.cuda.matmul.allow_tf32=False
    mesh=[a.load(home,k,m,e.SOURCE)for m in ("consistent","partial","graph")]
    cfg=s0.r.setup(home,k,"cg")
    tic=a.m.tick()
    rows=[]
    for j,kind in enumerate(COND):
        h,q,y,age,r=generate(mesh,cfg,k,kind,law,ic,7126+int(ic=="square")+10*j)
        (pr,dd,ca),pred,valid=infer(mesh,cfg,k,h,q)
        assert pr.isfinite().all()and dd.isfinite().all()
        C=t.center
        def ratio(a,b):
            return ((a-b[:,:,None]).norm(dim=-1).sum((0,1))/b.norm(dim=-1).sum()).tolist()
        sh=ratio(C(pr),C(y))
        full=ratio(pr,y)
        for idm,mode in enumerate(s.MODES):
            rows.append(dict(panel=k,basis=ic,law=law,task=kind,n=len(h),mode=mode,
                     correct=float((pred==a.NAMES.index(law)).double().mean()),
                     solver=float(valid.double().mean()),clock=float((age==ca[:,:,-1]).double().mean()),
                     shape=sh[idm],raw=full[idm],outer=float(dd[:,:,idm,0].median()),
                     deeper=float(dd[:,:,idm,4].median()),speed=float(dd[:,:,idm,8].median())))
        print(i,kind,round(sh[0],7),round(sh[-4],7),round(a.m.tick()-tic,1),flush=True)
    ar.put(root/f"{i}.json",dict(rows=rows,source=e.SOURCE,seconds=a.m.tick()-tic))
    print("end",i,flush=True)


def seal(root,home):
    import pandas as pd
    data=[ar.get(root/f"{i}.json")for i in range(8)]
    rows=[r for v in data for r in v["rows"]]
    table(root/"results.csv",rows)
    df=pd.DataFrame(rows)
    agg=df.groupby(["task","mode"])[["correct","solver","clock","shape","raw","outer","deeper","speed"]].mean().reset_index()
    table(root/"avg.csv",agg.to_dict(orient="records"))
    for name in COND:
        g=agg[agg.task==name].set_index("mode")
        print(name,g["shape"].idxmin(),g.iloc[0]["correct"],g.iloc[0]["clock"],g.iloc[0]["solver"],
             *(round(g.loc[z,"shape"],9)for z in ("Bare","Stack","Marginal","Band","Diffuse")),round(g["shape"].min(),9))
    print("times",*[round(v["seconds"],2)for v in data])
    archive(home,root,["results.csv","avg.csv"],"pack325_")


if __name__=="__main__":
    name,path,i=sys.argv[1:]
    assert name==STAGE
    if i=="summary":seal(Path(name),Path(path))
    else:run(Path(name),Path(path),int(i))
