"""Independent replication of the exterior screen on H325 tasks and fresh seeds."""
from .cross325 import a,s0,e,ar,table,archive,generate,infer,COND,JOBS,t,sys,Path,torch
from . import subspace330 as s
STAGE="repeat331a"


@torch.no_grad()
def run(root,home,i):
    k,ic,law=JOBS[i]
    torch.backends.cuda.matmul.allow_tf32=False
    mesh=[a.load(home,k,m,e.SOURCE)for m in ("consistent","partial","graph")]
    cfg=s0.r.setup(home,k,"cg")
    tic=a.m.tick()
    rows=[]
    for j,kind in enumerate(COND):
        h,q,y,age,r=generate(mesh,cfg,k,kind,law,ic,36381+int(ic=="square")+10*j)
        (pr,dd,ca),pred,valid=infer(mesh,cfg,k,h,q,predictor=s.predict)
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
                     deeper=float(dd[:,:,idm,2].median()),fraction=float(dd[:,:,idm,12].median()),benefit=float(dd[:,:,idm,-1].mean()),mse=float((pr[:,:,idm]-y).square().sum(-1).mean())))
        print(i,kind,round(sh[0],7),round(sh[18],7),round(a.m.tick()-tic,1),flush=True)
    ar.put(root/f"{i}.json",dict(rows=rows,source=e.SOURCE,seconds=a.m.tick()-tic))
    print("end",i,flush=True)


def seal(root,home):
    import pandas as pd
    data=[ar.get(root/f"{i}.json")for i in range(8)]
    rows=[r for v in data for r in v["rows"]]
    table(root/"results.csv",rows)
    df=pd.DataFrame(rows)
    agg=df.groupby(["task","mode"])[["correct","solver","clock","shape","raw","outer","deeper","fraction","benefit","mse"]].mean().reset_index()
    table(root/"avg.csv",agg.to_dict(orient="records"))
    for name in COND:
        g=agg[agg.task==name].set_index("mode")
        print(name,g["shape"].idxmin(),g.iloc[0]["correct"],g.iloc[0]["clock"],g.iloc[0]["solver"],
             *(round(g.loc[z,"shape"],9)for z in ("Base","Hindcast","Consensus","Profile","Credible","Adversarial","Unit")),round(g["shape"].min(),9))
    print("times",*[round(v["seconds"],2)for v in data])
    archive(home,root,["results.csv","avg.csv"],"pack331_")


if __name__=="__main__":
    name,path,i=sys.argv[1:]
    assert name==STAGE
    if i=="summary":seal(Path(name),Path(path))
    else:run(Path(name),Path(path),int(i))
