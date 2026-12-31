"""Four-frequency resolution tests on prior panels and analytic laws."""
from pathlib import Path
import time,sys,torch,numpy as np
from . import law158 as sim,scale159 as m,dev157 as a,report150 as r
from .design80 import ctr,rms
from .registry import ar,save,table
from .report69 import archive

ROOT="scale159a"
LABELS=("Wake","Layer","Scatter","Thermal","Elastic","Arena","Vortex","Drop")
KINDS=(6,14)
NAMES=m.NAMES+("H53","Smooth","LocalAxis","Aniso","Zero")


def controls(bank):
    s=bank[:,20:]
    return [s[:,:,a.f.b.kr.NAMES.index(k)]for k in ("Smooth","LocalAxis","Aniso")]


def spatial(prior,bank,g):
    smooth,axis,aniso=controls(bank)
    return (.23*prior[:,20:]+.43*smooth+.34*aniso if g==14 else
            .2*prior[:,20:]+.36*axis+.44*aniso)


@torch.no_grad()
def run(root,home,i):
    start=a.f.b.timecheck()
    rows=[]
    summary=[]
    for p in (sim.CASES[i]+"_6",LABELS[i],sim.CASES[i]+"_14"):
        for g in (14,4):
            path=root/f"{p}_{g}.npz"
            if path.with_suffix(".json").is_file():
                note=ar.get(path.with_suffix(".json"))
                assert ar.stamp(path)==note["sha"]
                print("kept",p,g,flush=True)
                continue
            if p in LABELS:
                (h,q,prior,tr,bank),y=a.data(home,p,g)
            else:
                band=int(p.split("_")[1])
                h,q,y,*_=sim.draw(i,g,band)
                h,q=h.float(),q.float()
                bank=a.f.b.kr.packet(h,q,g)[0].double()
                prior=a.f.b.valid_h53(a.f.b.frozen.p.anchor(home,0,"cuda"),h,q,g)
            stamp=a.f.b.clock("cuda")
            inputs=m.generate(h,q,g)
            elapsed=a.f.b.clock("cuda")-stamp
            local=spatial(prior,bank,g)
            out,diag=m.combine(*inputs,local,prior[:,20:],g)
            extra=torch.stack([prior[:,20:],*controls(bank),prior[:,20:]*0.],2)
            value=ctr(torch.cat((out,extra),2))
            score=a.d.score(p,g,y,value,NAMES,0)
            iy=inputs[0][:,:,:,:,0]
            bb=rms(iy-y[:,:,None,None]).flatten(2,3).amin(-1).sum()/rms(y).sum()
            stat=dict(panel=p,gap=g,n=len(h),seconds=elapsed,per_query=float(bb),
                      **dict(zip(m.DETAILS,diag.mean((0,1)).tolist())))
            sha=save(path,pred=inputs[0].cpu().numpy(),stats=inputs[1].cpu().numpy())
            ar.put(path.with_suffix(".json"),dict(sha=sha,scores=score,stats=stat))
            print(p,g,round(elapsed,1),*[round(float(v),6)for v in (stat["use"],score[0]["error"],
                  score[1]["error"],score[15]["error"],score[-5]["error"],score[-4]["error"],bb)],flush=True)
    print("end",i,round(a.f.b.clock("cuda")-start,1),flush=True)


def summary(root,home):
    stats=[]
    scores=[]
    for p in LABELS+tuple(case+"_"+str(k) for k in KINDS for case in sim.CASES):
        for g in (14,4):
            path=root/f"{p}_{g}.npz"
            note=ar.get(path.with_suffix(".json"))
            assert ar.stamp(path)==note["sha"]
            scores.extend(note["scores"])
            stats.append(note["stats"])
    table(root/"diag.csv",stats)
    table(root/"scores.csv",scores)
    groups=[]
    for g in (14,4):
        for label,sets in (("Old",LABELS),("Narrow",tuple(k+"_6"for k in sim.CASES)),("Broad",tuple(k+"_14"for k in sim.CASES))):
            values=[q for q in scores if q["panel"]in sets and q["gap"]==g]
            avg={k:np.mean([v["error"]for v in values if v["method"]==k])for k in NAMES}
            assert len(values)==8*len(NAMES)
            groups.extend(dict(group=label,gap=g,method=k,error=v)for k,v in avg.items())
            print(label,g,min(avg,key=avg.get),*(round(avg[k],5)for k in ("Adaptive","Spatial","Conditional","Simple","Forced","NoPrior","Reverse","Smooth")))
    table(root/"group.csv",groups)
    archive(home,root,["scores.csv","diag.csv","group.csv"],"pack159_")


if __name__=="__main__":
    name,path,i=sys.argv[1:]
    if i=="summary":summary(Path(name),Path(path))
    else:run(Path(name),Path(path),int(i))
