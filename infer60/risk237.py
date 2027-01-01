"""H237. Audit the assumptions behind the geometric bound on held-out truth."""
from pathlib import Path
import sys,numpy as np,torch
from . import score235 as s,compat234 as b,predict233 as a,select233 as r,bank232 as z,report150 as rep
from .registry import ar,table,save,SLOTS
from .report69 import archive
from .design80 import ctr,rms
COMPARE="a463cb2082f7ab9c8ebf85b9eeac93625e8839b15d022c2c585e994306a63108"
SCORES="0c01dcea128974bdda114348a9d74468dbbc7926fa84bb46b4b41f4c6a499462"
STAGE="risk237a"
LABELS=("declared","calibrated")


def mean(t):return float(t.double().mean())if t.numel()else ""
def rat(x,y):return float(x.sum()/y.sum())if y.numel()and y.sum()>0 else ""


def panel(home,root,i,k,clk,doc,comp,bank):
    fixed=r.READS
    names=doc["names"]
    frame,_,raw,m=z.read(home,k,bank)
    truth,runs,age=s.packet(home,k)
    point=a.read(home/a.STAGE,doc,i,clk,k)
    file=b.path(home/b.STAGE,i,clk,k)
    v=s.gpu(ar.load(file,comp["files"][file.name])["bracket"])
    q=lambda name:torch.as_tensor(point[name],device="cuda")
    pred=q("pred")
    alt=ctr(pred[:,:,[names.index(name)for name in fixed]])
    norm=rms(alt)
    y=ctr(truth[:,:,None,:]if truth.ndim==3 else truth)
    # Treat both incompatible alternatives conjunctively for coverage,
    # and retain their equal weight for mean error.
    dy=rms(alt[:,:,None,:,:]-y[:,:,:,None,:])
    base=rms(y)
    zero=base.mean(2)
    worst=dy.amax(2)
    observed=dy.mean(2)
    improvement=(dy<base[:,:,:,None]).all(2)
    p=[]
    for field,label in (("rad","raw"),("calibrated","calibrated")):
        rad=q(field)
        # Allow tiny floating point noise for comparing the radius.
        inside=worst[...,None]<=rad+2.e-14
        good=inside.all(1)
        take=(rad*2.<norm[:,:,:,None])
        accepted=take.all(1)
        failed=take&~improvement[:,:,:,None]
        bad=(failed&inside&(norm[:,:,:,None]-2*rad>1.e-12))
        assert not bad.any()
        for j,method in enumerate(fixed):
            for h,scale in enumerate(r.PROFILE):
                use=accepted[:,j,h]
                each=take[:,:,j,h]
                signal=norm[:,:,j]
                err=observed[:,:,j]
                p.append(dict(slot=i,clock=clk,panel=k,method=method,kind=label,reference=scale,
                    queries=each.numel(),records=len(y),covered=int(inside[:,:,j,h].sum()),
                    both=int(good[:,j,h].sum()),accepted=int(each.sum()),joint=int(use.sum()),
                    unsafe=int(failed[:,:,j,h].sum()),missed=int((each&~inside[:,:,j,h]).sum()),
                    unsafe_joint=int((use&~improvement[:,:,j].all(1)).sum()),
                    margin=mean(rad[:,:,j,h]),amplitude=mean(signal),error=mean(err),
                    mass=float(zero.sum()),loss=float(err.sum()),
                    selective_mass=float(zero[each].sum()),selective_loss=float(err[each].sum()),
                    joint_mass=float(zero[use].sum()),joint_loss=float(err[use].sum())))
    x=ctr(frame[1].reshape(len(y),2,-1,16))
    retained=q("accepted")
    radii=q("radii")
    stats=q("stats")
    inflation=stats[:,:,10]
    rel=stats[:,:,8]*stats[:,:,11]
    orig=radii/inflation[:,:,None]
    eg=rms(x[:,:,None,:,:]-y[:,:,:,None,:]).amax(2)
    breach=((eg>radii)&retained).any(2)
    pre=((eg>orig)&retained).any(2)
    ok=v[:,:,0,1]<=1.+b.EPS
    win=rms(ctr(pred[:,:,names.index("Intersection")])[:,:,None]-y).amax(2)
    failure=(win>rel+1.e-11)
    primary=rms(alt[:,:,0,None]-y).amax(2)
    raw_radius=q("rad")[:,:,0,0]
    adjusted=q("calibrated")[:,:,0,0]
    fal2=primary>raw_radius+1.e-11
    assert not ((failure|fal2)&~breach).any()
    assert not ((~ok)&~pre).any()
    mincover=(eg/orig.clamp_min(1.e-20)).masked_fill(~retained,0.).amax(2)
    u=q("optimizer").clamp_min(0.)
    bad=~ok
    lower=rms(y[:,:,0]-y[:,:,-1])*.5
    info=dict(slot=i,panel=k,clock=clk,count=bad.numel(),feasible=int(ok.sum()),infeasible=int(bad.sum()),
        original_miss=int(pre.sum()),repaired_miss=int(breach.sum()),required=float(mincover.median()),
        original_false_conflict=int((pre&ok).sum()),primary_miss=int(fal2.sum()),intersection_miss=int(failure.sum()),
        corrected_miss=int((primary>adjusted).sum()),premise_fail=int(((failure|fal2)&~breach).sum()),
        mean_repair=mean(inflation),variance=mean(q("variance")),dualgap=mean(u),upper=mean(rel),
        raw_loss=mean(observed[:,:,0]),lower_bound=mean(lower),joint_invisible=int((lower>adjusted).sum()),
        corrected_signal=mean(adjusted),strict_cover=mean(((primary<=adjusted).all(1))),
        nretained=mean(stats[:,:,9]),baseline=mean(zero),move=mean(stats[:,:,18]),
        retreat=mean(stats[:,:,15]),motion=mean(stats[:,:,4]),signal=mean(norm[:,:,0]))
    return p,info


def run(root,home,i):
    z.p.b.timecheck()
    doc=z.load(home/a.STAGE,s.LOCK)
    comp=z.load(home/b.STAGE,COMPARE)
    assert comp["decision"]==s.LOCK
    bank=z.load(home/z.STAGE,a.BANK)
    records=[]
    audit=[]
    for k in s.H[i:]+s.H[:i]:
        for clk in s.CLK:
            p,row=panel(home,root,i,k,clk,doc,comp,bank)
            records.extend(p)
            audit.append(row)
        print(k,row["premise_fail"],row["original_miss"],row["strict_cover"],flush=True)
    table(root/f"risk{i}.csv",records)
    table(root/f"premise{i}.csv",audit)
    print("end",i,flush=True)


def seal(root,home):
    parts=[v for i in SLOTS for v in rep.read(root/f"risk{i}.csv")]
    tests=[v for i in SLOTS for v in rep.read(root/f"premise{i}.csv")]
    assert len(parts)==8*23*2*2*10*4 and len(tests)==368
    pooled={}
    for row in parts:
        key=tuple(row[k]for k in ("clock","panel","method","kind","reference"))
        acc=pooled.setdefault(key,{k:row[k] for k in ("clock","panel","method","kind","reference")})
        for k,v in row.items():
            if k in ("clock","panel","method","kind","reference","slot"):continue
            acc[k]=acc.get(k,0.)+float(v)
    for row in pooled.values():
        for k in ("margin","amplitude","error"):row[k]/=8
        for metric,n,d in (("cover","both","records"),("declaration","accepted","queries"),
                     ("selectivity","joint","records"),("false_fraction","unsafe","accepted"),
                     ("conditional_risk","selective_loss","selective_mass"),
                     ("relative","loss","mass"),("joint_risk","joint_loss","joint_mass")):
            row[metric]=row[n]/row[d]if row[d] else ""
    table(root/"selection.csv",list(pooled.values()))
    table(root/"premise.csv",tests)
    for j,g in enumerate(s.SETS):
        w=[pooled[("fixed",k,r.PRIMARY,"calibrated","dual")]for k in g]
        print("set",j,*[round(np.mean([t[q]for t in w]),5)for q in ("cover","declaration","selectivity")],
             "false/accept",int(sum(t["unsafe"]for t in w)),int(sum(t["accepted"]for t in w)))
    print("premises",{k:sum(int(r0[k])for r0 in tests) for k in ("count","infeasible","original_miss","repaired_miss","primary_miss","premise_fail")})
    archive(home,root,["selection.csv","premise.csv"],"pack237_")


if __name__=="__main__":
    folder,home,i=sys.argv[1:]
    assert folder==STAGE
    if i=="summary":seal(Path(folder),Path(home))
    else:run(Path(folder),Path(home),int(i))
