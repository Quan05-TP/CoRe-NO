"""H238. Retrospective oracle and representation diagnostics. Not deployable.

Bound the best possible convex combination within the actual prediction
support. This diagnoses missing responses separately from selection loss.
"""
from . import score235 as s,bank232 as z,predict233 as p,report150 as rep
from .registry import ar,save,table,SLOTS
from .report69 import archive
from pathlib import Path
import torch,numpy as np,sys
from .design80 import ctr,rms
STAGE="audit238a"
LOCK="0c01dcea128974bdda114348a9d74468dbbc7926fa84bb46b4b41f4c6a499462"


def hull(v,y,m,iters=250):
    # Solve a projection with pairwise weight transfers. At every feasible
    # trial z, the residual direction gives a separating-hyperplane lower
    # bound on the distance. Filtering invalid centers does not alter y.
    w=v-y[:,None,:]
    d=rms(w)
    a=d.masked_fill(~m,torch.inf).argmin(1)
    t=torch.arange(len(w),device="cuda")
    q=torch.zeros_like(d)
    q[t,a]=1.
    lo=torch.zeros(len(v),device="cuda",dtype=v.dtype)
    hi=d[t,a]
    for step in range(iters+1):
        center=(w*q[...,None]).sum(1)
        n=rms(center)
        grad=(w*center[:,None]).mean(2)
        i=grad.masked_fill(~m,torch.inf).argmin(1)
        j=grad.masked_fill(q<=0.,-torch.inf).argmax(1)
        lo=torch.maximum(lo,grad[t,i]/n.clamp_min(1.e-18))
        hi=torch.minimum(hi,n)
        frac=(grad[t,j]-grad[t,i])/(w[t,i]-w[t,j]).square().mean(1).clamp_min(1.e-25)
        frac=torch.minimum(frac.clamp_min(0.),q[t,j])*(i!=j)
        q[t,i]+=frac
        q[t,j]-=frac
    assert ((lo-hi)<1.e-9).all() and q.min()>=0. and (q.sum(1)-1.).abs().max()<1.e-10
    return lo,hi,d.masked_fill(~m,torch.inf).amin(1)


def moment(x,y):
    num=(x*y).mean(-1)
    sy=rms(y)
    sx=rms(x)
    return dict(ratio=float(rms(x-y).sum()/sy.sum()),scale=float(sx.sum()/sy.sum()),
                cosine=float((num/(sx*sy).clamp_min(1.e-25)).mean()),
                gain=float(num.sum()/sx.square().sum().clamp_min(1.e-25)),
                sign_rate=float((num>0).double().mean()))


def analyze(home,k,doc,bank,score):
    arrays=[]
    phy=[]
    losses=[]
    d,ex,raw,m=z.read(home,k,bank)
    truth,meta,age=s.packet(home,k)
    y=ctr(s.responses(truth)).flatten(0,1)
    x=ctr(d[1])
    valid=d[2]
    flux=ctr(ex["flux"][:,0])
    # The rough fallback uses the same 16 candidates. A zero prediction
    # is always retained. Prior-level adjustments have zero contrast.
    extra=torch.cat([x,flux[:,None]],1)
    ok=torch.cat((valid,ex["flux_ok"][:,None]),1)
    def extend(v):return v.repeat_interleave(2,0)if truth.ndim==4 else v
    den=rms(y).sum()
    n=len(y)
    u,v,o=hull(extend(extra),y,extend(ok))
    alone=rms(extend(x)-y[:,None]).masked_fill(~extend(valid),torch.inf)
    f0=extend(torch.as_tensor(raw["physics"],device="cuda").flatten(0,1))
    for b,off in (("coarse",0),("fine",5)):
        h=f0[:,off:off+5]
        phase=extend(age.flatten())
        g=h[:,1].round().long()
        counts=[int((g==index).sum())for index in range(4)]
        phy.append(dict(panel=k,branch=b,count=n,diff=counts[0],reaction=counts[1],flux=counts[2],vortex=counts[3],
               age=int((h[:,0]==phase).sum()),off_by=float((h[:,0]-phase).abs().mean()),
               cv=float(h[:,2].median()),hold=float(h[:,3].median()),prior=float(h[:,4].median())))
    for index,branch in enumerate(z.b.p.TYPES):
        if not valid[:,index].all():continue
        losses.append(dict(panel=k,branch="atom_"+branch,**moment(extend(x[:,index]),y)))
    raw_names=m["names"]
    picked=[]
    for src in ("kernel","analytic","oblique","fine","base","nonlinear","frozen","spectral"):
        cluster=[h for h,tag in enumerate(raw_names)if tag.startswith(src+"_")]
        if not cluster:continue
        b0=extend(ctr(s.gpu(raw["raw"][:,:,cluster]).flatten(0,1)))
        values=rms(b0-y[:,None]).sum(0)
        best=int(values.argmin())
        losses.append(dict(panel=k,branch="best_"+raw_names[cluster[best]],**moment(b0[:,best],y)))
        picked.append(rms(b0-y[:,None]).min(1).values)
    branch_min=torch.stack(picked,1).amin(1)
    for clk in s.CLK:
        f=s.file(home/s.STAGE,k,clk)
        sc,lock=z.checked(f,score["files"][f.name])
        q=np.array(sc["cube"][:,0]).mean(0)
        names=lock["names"]
        pos=names.index(s.PRIMARY)
        other=q[:,:341].sum(0).argmin()
        ctrl,load=s.old(home,k)
        first=[]
        for i in SLOTS:
            pred=p.read(home/p.STAGE,doc,i,clk,k)
            metrics=pred["stats"].reshape(-1,len(p.rule.FIELDS))
            tag=lambda v:float(metrics[:,p.rule.FIELDS.index(v)].mean())
            z1=extend(ctr(s.gpu(pred["pred"][:,:,0]).flatten(0,1)))
            diff=rms(z1-y)
            assert (diff>=u-1.e-8).all()
            estimate,level=load(i,clk)
            near=extend(ctr(estimate[:,:,other]).flatten(0,1))
            e0=rms(near-y)
            first.append(near)
            if i==0:
                for col in ("Recover233","Direct","Rank","Fallback","Active","Screened","Upper","NoMotion","NoRetreat"):
                    arr=extend(ctr(s.gpu(pred["pred"][:,:,doc["names"].index(col)]).flatten(0,1)))
                    losses.append(dict(panel=k,branch=clk+"_seed0_"+col,**moment(arr,y)))
            # Benefit from a perfect choice or perfect amplitude is diagnostic.
            alignment=(z1*y).mean(-1)
            projection=z1*(alignment/z1.square().mean(1).clamp_min(1.e-20)).clamp_min(0.)[:,None]
            rat=lambda x:float(x.sum()/den)
            arrays.append(dict(panel=k,clock=clk,slot=i,lower=rat(u),upper=rat(v),best17=rat(o),
                best16=rat(alone.amin(1)),best_engine=rat(branch_min),fit=rat(diff),scale_oracle=rat(rms(projection-y)),
                old=names[other],old_error=rat(e0),inside_old=rat(torch.minimum(v,e0)),
                retreat=tag("boundary"),motion=tag("direction"),spatial=tag("rough"),
                credible=tag("balls"),count=n,age_first=float((phase==13).double().mean())))
        losses.append(dict(panel=k,branch=clk+"_old_mean_"+names[other],**moment(torch.stack(first).mean(0),y)))
    return arrays,phy,losses


@torch.no_grad()
def run(root,home,i):
    z.p.b.timecheck()
    doc=z.load(home/p.STAGE,s.LOCK)
    bank=z.load(home/z.STAGE,p.BANK)
    score=z.load(home/s.STAGE,LOCK)
    for k in s.H[i::8]:
        result=analyze(home,k,doc,bank,score)
        for key,rows in zip(("oracle","physics","gain"),result):
            table(root/f"{key}_{k}.csv",rows)
        print(k,*[round(result[0][0][t],7) for t in ("lower","upper","fit","old_error")],flush=True)
    print("end",i,flush=True)


def seal(root,home):
    out=[]
    for key in ("oracle","physics","gain"):
        rows=[r for k in s.H for r in rep.read(root/f"{key}_{k}.csv")]
        table(root/(key+".csv"),rows)
        out.append(key+".csv")
        if key=="oracle":
            short=[]
            for k in s.H:
                for c in s.CLK:
                    z1=[r for r in rows if r["panel"]==k and r["clock"]==c]
                    assert len(z1)==8
                    v=dict(panel=k,clock=c,control=z1[0]["old"])
                    for t in z1[0]:
                        if t not in ("panel","clock","old","slot"):v[t]=np.mean([float(e[t])for e in z1])
                    short.append(v)
                    if c=="fixed":print(k,*("%.5g"%v[t]for t in ("fit","old_error","lower","upper","best17","best_engine","scale_oracle","retreat","motion")))
            table(root/"summary.csv",short)
            out.append("summary.csv")
    archive(home,root,out,"pack238_")


if __name__=="__main__":
    folder,home,i=sys.argv[1:]
    assert folder==STAGE
    if i=="summary":seal(Path(folder),Path(home))
    else:run(Path(folder),Path(home),int(i))
