"""H339. Cross the exact primary with five forward regimes and fresh coefficients."""
from .cross325 import a,s0,e,ar,table,archive,generate,COND,JOBS,t,sys,Path,torch,solver,profile,p,save
from . import gate333 as g
r=g.r
u=r.u
STAGE="stress339a"
SEED=396180
MODES=tuple("330_"+z for z in r.MODES)+tuple("333_"+z for z in g.MODES)+tuple("323_"+z for z in u.MODES)
MAIN="333_Pullback"
def joint(*args):
    P,m,c=r.predict(*args)
    X,Q=g.a.predict(*args)
    extra,sc,alpha=g.decide(P,m,c,X,Q)
    ref,w,age,index=u.predict(*args)
    # No query uses the other as a reference. Both predictions are scored.
    return torch.cat([P,extra,ref],2),m,c,X,Q,sc[:,:,11],w

def infer(mesh,config,k,h,q,predictor=joint):
    c,info,aux,ctx,choice=profile(mesh,k,h,q)
    ctx,choice=t.profile(aux,"inner")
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




def ratios(x,y):
    return ((x-y[:,:,None]).norm(dim=-1).sum((0,1))/y.norm(dim=-1).sum()).tolist()


@torch.no_grad()
def run(root,home,i):
    k,ic,law=JOBS[i]
    torch.backends.cuda.matmul.allow_tf32=False
    mesh=[a.load(home,k,m,e.SOURCE)for m in ("consistent","partial","graph")]
    cfg=s0.r.setup(home,k,"cg")
    tic=a.m.tick()
    rows=[];files={}
    for j,kind in enumerate(COND):
        h,q,y,age,rate=generate(mesh,cfg,k,kind,law,ic,SEED+int(ic=="square")+10*j)
        (pr,m,ca,X,Q,sc,w),pred,valid=infer(mesh,cfg,k,h,q)
        arrays=dict(P=pr,m=m,clock=ca,X=X,Q=Q,sc=sc,external=w,Y=y,age=age,law=pred,valid=valid)
        assert all(v.isfinite().all()for v in arrays.values())
        files[str(j)]=save(root/f"{i}_{j}.npz",**{n:v.cpu().numpy()for n,v in arrays.items()})
        C=t.center
        sh=ratios(C(pr),C(y))
        full=ratios(pr,y)
        offset=((pr-y[:,:,None]).mean(-1).abs().sum((0,1))*4./y.norm(dim=-1).sum()).tolist()
        d=C(pr[:,:,6]-y).square().sum(-1)-C(pr[:,:,51]-y).square().sum(-1)
        active=sc[...,0]>.5
        hit=(d>0)&active
        for idm,mode in enumerate(MODES):
            rows.append(dict(panel=k,basis=ic,law=law,task=kind,n=len(h),mode=mode,
                     correct=float((pred==a.NAMES.index(law)).double().mean()),
                     solver=float(valid.double().mean()),clock=float((age==ca[:,:,-1]).double().mean()),
                     shape=sh[idm],raw=full[idm],level=offset[idm],moved=int(active.sum()),improved=int(hit.sum()),
                     bound=float(sc[...,4].mean()),actual=float(d.mean())))
        print(i,kind,round(sh[6],7),round(sh[51],7),round(a.m.tick()-tic,1),flush=True)
    ar.put(root/f"{i}.json",dict(rows=rows,source=e.SOURCE,files=files,seconds=a.m.tick()-tic))
    print("end",i,flush=True)


def seal(root,home):
    import pandas as pd
    data=[ar.get(root/f"{i}.json")for i in range(8)]
    rows=[r for v in data for r in v["rows"]]
    keep={}
    for i,v in enumerate(data):
        for j,h in v["files"].items():
            name=f"{i}_{j}.npz"
            assert ar.stamp(root/name)==h
            keep[name]=h
    table(root/"results.csv",rows)
    df=pd.DataFrame(rows)
    assert len(rows)==len(JOBS)*len(COND)*len(MODES)
    agg=df.groupby(["task","mode"])[["correct","solver","clock","shape","raw","level","moved","improved","bound","actual"]].mean().reset_index()
    table(root/"avg.csv",agg.to_dict(orient="records"))
    for name in COND:
        w=agg[agg.task==name].set_index("mode")
        print(name,w["shape"].idxmin(),*(round(w.loc[z,"shape"],9)for z in ("330_Profile",MAIN,"330_Unit")),round(w["shape"].min(),9))
    secs=[v["seconds"]for v in data]
    print("times",*[round(v,2)for v in secs])
    ar.put(root/"sealed.json",dict(files=keep,source=e.SOURCE,seed=SEED,seconds=secs,modes=MODES))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["results.csv","avg.csv","sealed.json"],"pack339_")


if __name__=="__main__":
    name,path,i=sys.argv[1:]
    assert name==STAGE
    if i=="summary":seal(Path(name),Path(path))
    else:run(Path(name),Path(path),int(i))
