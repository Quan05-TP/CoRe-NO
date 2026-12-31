"""Carbon consultation 3. Retrospective comparison on opened records only."""
from pathlib import Path
import sys,time,torch,numpy as np
from . import panel156 as m,audit155 as a,report150 as r
from .design80 import rms,ctr
from .registry import ar,save,table
from .report69 import archive

STAGE="panel156a"
LABELS=m.NAMES+a.NAMES


def safety(h,q,g):
    x,y=m.inputs(h,q,g)
    device=h.device
    W=m.systems(h,g)
    old=m.predict(x,W)
    for j in range(4):
        bad=h.clone()
        cells=np.unique(m.l.past(g)[2][j*5:j*5+5].flatten())
        bad[:,cells]+=torch.sin(torch.arange(len(cells),device=device)).double().to(h.dtype)
        new=m.systems(bad,g)
        # The entire omitted corner is absent from this fit.
        torch.testing.assert_close(new[:,1+j],W[:,1+j],atol=1.e-8,rtol=1.e-7)
        b,z=m.inputs(bad,q,g)
        torch.testing.assert_close(b,x,atol=0,rtol=0)
    pred,weight,_,_=m.fit(h,q,g)
    flip=m.fit(-h,-q,g)[0]
    torch.testing.assert_close(flip,-pred,atol=1.e-8,rtol=1.e-7)
    assert not m.fit(h*0.,q*0.,g)[0].any()
    noise=q.clone()
    noise[:,1:]=noise[:,1:]*3.-.9
    torch.testing.assert_close(m.fit(h,noise,g)[0][:,0],pred[:,0],atol=1.e-8,rtol=1.e-7)
    # Verify the Hermitian convention using an explicit complex multiplication.
    R,S,P,E,noise,trend,back,maps=m.prepare(h,g)
    B=R.clone()
    B[...,1,1]+=P
    z=m.real(B.flatten(-2).transpose(-1,-2))
    u=torch.cat([z[:,:,k]@maps[k]for k in range(9)],2)[:,:,back].reshape(len(h),5,91,91)
    torch.testing.assert_close(u,u.transpose(-2,-1),atol=1.e-7,rtol=1.e-9)
    i=1
    ref=(B[0,0,:,0,i,None]*torch.complex(maps[i][:32],-maps[i][32:])).sum(0).real
    torch.testing.assert_close(u[0,0,:33,33:66].flatten(),ref.unflatten(0,(49,33))[:33].flatten())
    print("checks",g,float((flip+pred).abs().max()),flush=True)


@torch.no_grad()
def run(root,home,i):
    start=a.d.b.timecheck()
    scores=[]
    diag=[]
    for j,(p,g,(h,q,pr,traces,bank),y)in enumerate(a.views(home,0,"cuda")):
        if j%8!=i:continue
        if not scores:safety(h[:1],q[:1,:2],g)
        t=a.d.b.clock("cuda")
        out,coef,spec,tps=m.run(h,q,g)
        t=a.d.b.clock("cuda")-t
        assert torch.isfinite(out).all()
        comparison=a.collect(pr,traces,bank)
        pred=torch.cat([out,comparison[:,20:]],2)
        results=a.d.score(p,g,y,pred,LABELS,0)
        scores.extend(results)
        idx=m.NAMES.index("Panel")
        for k,name in enumerate(m.VAR):
            diag.append(dict(panel=p,gap=g,method=name,seconds=t,n=len(h),requests=q.size(1),
                  alpha=float(coef[:,k,0].mean()),beta=float(coef[:,k,1].mean()),positive=float(
                  (coef[:,k,1]>.001).float().mean())))
        print(p,g,round(t,2),*[round(v["error"],6)for v in results[:6]],flush=True)
    table(root/f"diag{i}.csv",diag)
    table(root/f"scores{i}.csv",scores)
    print("end",i,round(a.d.b.clock("cuda")-start,1),flush=True)


def summary(root,home):
    rows=[v for j in range(8)for v in r.read(root/f"scores{j}.csv")]
    diag=[v for j in range(8)for v in r.read(root/f"diag{j}.csv")]
    assert len(rows)==32*len(LABELS)==len({(v["panel"],v["gap"],v["method"])for v in rows})
    table(root/"scores.csv",rows)
    table(root/"diag.csv",diag)
    group={"Analytic":a.d.b.TRAIN[:6],"Public":a.d.b.TRAIN[6:],"Challenge":a.d.b.VALID,"H140":a.d.b.PARTS}
    result=[]
    for g in (14,4):
        for study,ps in group.items():
            group_score=[]
            for name in LABELS:
                z=[float(v["error"])for v in rows if v["panel"]in ps and v["method"]==name and v["gap"]==str(g)]
                assert len(z)==len(ps)
                group_score.append(np.mean(z))
                result.append(dict(group=study,gap=g,method=name,error=np.mean(z)))
            print(g,study,*(round(x,5)for x in group_score[:7]),LABELS[np.argmin(group_score)],round(min(group_score),5))
        for p in ("Scatter","Thermal","Layer","Wake"):
            d={v["method"]:float(v["error"])for v in rows if v["panel"]==p and v["gap"]==str(g)}
            print(g,p,*[round(d[k],6)for k in LABELS[:8]],min(d,key=d.get),round(min(d.values()),6))
    table(root/"means.csv",result)
    archive(home,root,["scores.csv","diag.csv","means.csv"],"pack156_")


if __name__=="__main__":
    name,path,i=sys.argv[1:]
    assert name==STAGE
    if i=="summary":summary(Path(name),Path(path))
    else:run(Path(name),Path(path),int(i))
