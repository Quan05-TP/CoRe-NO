"""Development tests of increment-law fits, independent of H153."""
from pathlib import Path
import sys,time,numpy as np,torch
from . import law157 as m, dev141 as d,score150 as s,report150 as r,fore149 as f
from .registry import ar,save,table
from .design80 import ctr,rms
from .report69 import archive

PANELS=("Wake","Layer","Thermal","Scatter","Vortex","Arena","Elastic","Alfven","Plate","Cattaneo","ZK","Exchange","Internal","Drop","Vort","Ood")
NAMES=m.Q+tuple("Only"+k for k in m.SOLVERS)+("Local","H53","Smooth","History","Loose","Joint","Unshrink","Flat","Zero")
ROOT="dev157a"


def data(home,p,g,i=0,cap=None):
    if p in f.b.PARTS:
        h,q=f.b.observed(home,p,g,"cuda")
        trace,level=f.common.common(home,p,g,"cuda")
        bank,_=f.cache.read(home,p,g)
        h,q,trace,bank=[x[:cap]for x in (h,q,trace,bank)]
        anchor=f.b.frozen.p.anchor(home,i,"cuda")
        prior=f.b.valid_h53(anchor,h,q,g)
        y=torch.as_tensor(s.response(home,p,g)[:cap],device=h.device)
        return (h,q,prior,trace,bank),ctr(y.double())
    candidates=d.rows(home,i,"cuda",(p,))
    return next((v,y)for n,k,v,y in candidates if k==g)


def predict(pred,stats,prior,bank):
    w=stats[...,m.REPORT.index("weight")]
    tv=(w[...,None]*stats).sum(2)
    vote=(w[...,None,None]*pred).sum(2)
    primary=vote[:,:,0]
    error=tv[...,2]
    val=tv[...,1]
    act=tv[...,4]
    size=tv[...,5]
    basic=prior[:,20:]
    smooth=bank[:,20:,f.b.kr.NAMES.index("Smooth")]
    # A provisional baseline for development, identical across sources.
    local=.5*(basic+smooth)
    wt=1./(1.+(error/.35).square()+(val/.36).square())
    loose=1./(1.+(error/.9).square()+(val/.9).square())
    def mix(a):return local+a[...,None]*(primary-local)
    extra=[local,basic,smooth,mix(wt),mix(loose),mix(wt*act),mix(wt**.5),pred[:,:,:,0].mean(2),basic*0.]
    v=torch.cat([vote,pred[:,:,:,0],torch.stack(extra,2)],2)
    return v,tv


def scores(home,root,p,g,quick=False):
    t=f.b.clock("cuda")
    path=root/f"{p}{g}.npz"
    if path.with_suffix(".json").exists():
        assert ar.get(path.with_suffix(".json"))["sha"]==ar.stamp(path)
        return
    (h,q,a,tr,bank),y=data(home,p,g,cap=48 if quick and p=="Vort" else None)
    def launch(h,q):
        return m.run(h,q,g,128,9,3)
    t0=f.b.clock("cuda")
    pred,stats=launch(h,q)
    tend=f.b.clock("cuda")
    v,tv=predict(pred,stats,a,bank)
    rows=d.score(p,g,y,v,NAMES,0)
    den=rms(y).sum()
    rel=rms(pred[:,:,:,0]-y[:,:,None])
    best=rel.amin(2).sum()/den
    diag=dict(panel=p,gap=g,n=len(h),t=q.size(1),seconds=tend-t0,
              oracle=float(best),**dict(zip(m.REPORT,tv.mean((0,1)).tolist())))
    print(p,g,round(tend-t0,2),round(float(tv[...,1].median()),4),round(float(tv[...,2].median()),4),
          *[round(rows[NAMES.index(k)]["error"],5)for k in ("Fit","Free","H53","Smooth","History")],flush=True)
    key=save(path,pred=pred.cpu().numpy(),stats=stats.cpu().numpy())
    ar.put(path.with_suffix(".json"),dict(sha=key,rows=rows,diag=diag))


@torch.no_grad()
def run(home,root,i,quick):
    zero=f.b.timecheck()
    items=PANELS[:8]if quick else PANELS
    for p in items[i::8]:
        for g in (14,4):scores(home,root,p,g,quick)
    print("end",i,f.b.clock("cuda")-zero,flush=True)


def summary(root,home,quick):
    diag=[]
    rows=[]
    for p in (PANELS[:8]if quick else PANELS):
        for g in (14,4):
            path=root/f"{p}{g}.npz"
            note=ar.get(path.with_suffix(".json"))
            assert ar.stamp(path)==note["sha"]
            rows.extend(note["rows"])
            diag.append(note["diag"])
    table(root/"scores.csv",rows)
    table(root/"diag.csv",diag)
    archive(home,root,["scores.csv","diag.csv"],"pack157_")


if __name__=="__main__":
    job,path,i,*options=sys.argv[1:]
    quick="partial"in options
    if i=="summary":summary(Path(job),Path(path),quick)
    else:run(Path(path),Path(job),int(i),quick)
