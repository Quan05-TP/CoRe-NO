"""H271. Calibration, deployment and directional failure diagnostics.

All predictions and calibration factors were frozen before H269. The
ray and scale controls are hindsight diagnostics only. No calibration on
the reserve and no use of the other request for a deployment decision.
"""
import torch,numpy as np,sys,math
from pathlib import Path
from . import score269 as s,report150 as rep,boot270 as b
from .registry import ar,save,table,SLOTS
from .report69 import archive
p=s.p
STAGE="risk271a"
PRIMARY=p.MODELS.index(p.PRIMARY)
PROFILES=("pool","maximum")


def truth(home,k,doc):
    if k!="Simulation":return s.old.ctr(s.truth(home,k)).flatten(0,1)@p.f.r.dct("cuda").T
    return p.inputs(home,k,doc)["y"]


def assemble(home,doc,k,clk,y,ix):
    all0=[s.latest(home,doc,k,i,clk)for i in SLOTS]
    stack=lambda k:torch.stack([s.old.gpu(t[k])for t in all0])
    est=stack("coef")[:,:,:len(p.MODELS)]
    rad=stack("radius")
    mult=stack("factor")
    widths=rad[:,:,None]*mult[:,None]
    err=(est-y[None,:,None]).norm(dim=-1)
    sig=est.norm(dim=-1)
    ref=y.norm(dim=-1)
    unit=est/sig.clamp_min(1.e-30)[...,None]
    projection=(unit*y[None,:,None]).sum(-1)
    pos=projection.clamp_min(0.)
    ideal=(pos[...,None]*unit-y[None,:,None]).norm(dim=-1)
    opposing=(pos<=0)&(sig>1.e-12)&(ref[None,:,None]>1.e-12)
    def wide(z):return z[:,:,None,:,None]
    hit=wide(err)<=widths
    take=wide(sig)>2.*widths
    weak=wide(err)>=ref[None,:,None,None,None]
    assert not (hit&take&weak).any()
    target=ref[None,:,None,None,None]
    scores=dict(coverage=hit.unflatten(1,(-1,2)).all(2).double().mean((0,1)),fraction=take.double().mean((0,1)),
        count=take.double().sum((0,1)),covered=hit.double().mean((0,1)),
        violations=(take&weak).double().sum((0,1)),correct=(take&~weak).double().sum((0,1)),
        errors=(take*wide(err)).sum((0,1)),mass=(take*target).sum((0,1)),
        abs_radius=widths.mean((0,1))*.25,zero=(ref==0).sum().double()+widths.mean((0,1))*0.,
        point=err.sum((0,1))[None,:,None].expand(2,-1,len(p.PROFILES))/(8.*ref.sum()).clamp_min(1.e-30),
        fallback=torch.where(take,wide(err),target).sum((0,1))/(8.*ref.sum()).clamp_min(1.e-30))
    out={key:z.cpu().numpy()for key,z in scores.items()}
    rows=[]
    for a,band in enumerate(PROFILES):
        for j,model in enumerate(p.MODELS):
            for l,profile in enumerate(p.PROFILES):
                record={name:w[a,j,l]for name,w in out.items()}
                record.update(accepted_error=record["errors"]/record["mass"]if record["mass"]>0.else "",
                    precision=record["correct"]/record["count"]if record["count"]>0.else "")
                rows.append(dict(panel=k,clock=clk,model=model,distribution=band,profile=profile,records=len(y)//2,**record))
    shift=[]
    if k=="Simulation":
        cells=[(name,slice(j*384,(j+1)*384))for j,name in enumerate(p.f.a.data.GROUPS)]
    else:
        cells=[(name,slice(2*sl.start,2*sl.stop)if sl.start is not None else sl)for name,sl in s.slices(k)]
    for tag,sl in cells:
        v=ref[sl].sum()
        for j,name in enumerate(p.MODELS):
            x=sig[:,sl,j]
            y0=err[:,sl,j]
            alpha=(projection[:,sl,j]*x).sum()/x.square().sum().clamp_min(1.e-30)
            actual=(est[:,sl,j]*alpha.clamp_min(0.)-y[None,sl]).norm(dim=-1)
            # Absolute signal mass at the question level for a denominator check.
            ratio=lambda v0:float(v0.sum()/(v*8.))if v>0 else ""
            shift.append(dict(panel=k,subset=tag,clock=clk,model=name,records=len(ref[sl])//2,
                error=ratio(y0),relative_size=ratio(x),ray=ratio(ideal[:,sl,j]),wrong=ratio(opposing[:,sl,j]*ref[sl]),
                scalar_mse=float(alpha),postscale=ratio(actual),realized=float((y0<ref[sl]).double().mean()),
                stable=float((ref[sl]>1.e-12).double().mean()),mass=float(v*.25),
                main_coverage=float(hit[:,sl,0,j,0].unflatten(1,(-1,2)).all(2).double().mean()),
                main_fraction=float(take[:,sl,0,j,0].double().mean())))
    return rows,shift


def pointset(x,axis=-1):
    return x.norm(dim=axis)


def pool(v,c):
    return sum(float(r[c])for r in v)


@torch.no_grad()
def run(root,home,i):
    s.d.b.timecheck()
    doc,names=s.validate(home)
    doc[p.f.STAGE]=s.m.load(home/p.f.STAGE,p.b.LOCK)
    rows=[]
    shift=[]
    for k in p.TESTS[i::8]:
        y=truth(home,k,doc)
        for clk in s.CLOCKS:
            a,r=assemble(home,doc,k,clk,y,i)
            rows.extend(a)
            shift.extend(r)
            z=a[PRIMARY*len(p.PROFILES)]
            print(i,k,clk,z["coverage"],z["fraction"],flush=True)
    table(root/f"risk{i}.csv",rows)
    table(root/f"shift{i}.csv",shift)
    print("end",i,flush=True)


def seal(root,home):
    rows=[v for i in SLOTS for v in rep.read(root/f"risk{i}.csv")]
    shift=[v for i in SLOTS for v in rep.read(root/f"shift{i}.csv")]
    groups={k:[z for z in p.TESTS if z==k or z[:-1]==k]for k in ("Simulation",*s.SYSTEMS)}
    groups["All8"]=list(s.d.PARTS[:-2])
    table(root/"detail.csv",rows)
    table(root/"geometry.csv",shift)
    main=[]
    diagnosis=[]
    for clk in s.CLOCKS:
        for name,keys in groups.items():
            rr=[v for v in rows if v["panel"]in keys and v["clock"]==clk and v["model"]==p.PRIMARY]
            for ver in PROFILES:
                for scale in p.PROFILES:
                    r=[z for z in rr if z["distribution"]==ver and z["profile"]==scale]
                    assert len(r)==len(keys)
                    n=pool(r,"records")
                    total=pool(r,"count")
                    cov=pool(r,"coverage")/len(keys)
                    mass=pool(r,"mass")
                    item=dict(system=name,clock=clk,distribution=ver,profile=scale,trajectory_conditions=int(n),
                        coverage=cov,coverage_min=min(float(a["coverage"])for a in r),fraction=total/(16.*n),
                        accepted_seed_requests=int(total),wrong_seed_requests=int(pool(r,"violations")),
                        precision=pool(r,"correct")/total if total else "",accepted_loss=pool(r,"errors")/mass if mass else "",
                        abstention_loss=pool(r,"fallback")/len(keys),pooled=pool(r,"point")/len(keys))
                    main.append(item)
            ref=[v for v in shift if v["clock"]==clk and v["panel"]in keys and v["model"]==p.PRIMARY and
                      (v["panel"]=="Simulation"or v["subset"]=="pooled")]
            fields=("error","relative_size","ray","wrong","scalar_mse","postscale","realized","main_coverage","main_fraction")
            record={q:pool(ref,q)/len(ref)for q in fields}
            diagnosis.append(dict(system=name,clock=clk,**record))
            if clk=="fixed":print(name,*[round(record[k],5)for k in fields],flush=True)
    table(root/"primary.csv",main)
    table(root/"diagnosis.csv",diagnosis)
    outputs=["detail.csv","geometry.csv","primary.csv","diagnosis.csv"]
    ar.put(root/"sealed.json",dict(locks=s.PROOFS,files={k:ar.stamp(root/k)for k in outputs}))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["sealed.json",*outputs],"pack271_")


if __name__=="__main__":
    folder,home,i=sys.argv[1:]
    assert folder==STAGE
    if i=="summary":seal(Path(folder),Path(home))
    else:run(Path(folder),Path(home),int(i))
