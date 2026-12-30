"""Audit risk bounds and compare blended risks only on released H74 frames."""
from pathlib import Path
import torch,sys
from . import operator75 as op,shell75 as s,pilot75 as old
from reach53.budget import configure


def mix(g,scores):
    up=scores["Adaptive"]
    low=scores["Known"]
    u=scores["Base"].mean(-1,True).clamp_min(1.e-28)
    f=(low.amin(-1,True)/u).clamp(0.,1.)
    return {"Relative":low+(up-low)*f**6,
            "GapWeight":low+(up-low)/(1.+(8/g)**8),
            "Switch":torch.where(f>.75,up,low)}


@torch.no_grad()
def run(home,i):
    configure()
    g=(14,4)[i//2]
    p=old.db.SIM[i%2]
    book=old.old.card(home,"field",old.KEY)[0]
    def load(k):return torch.as_tensor(old.db.data(home,"field",book,p,1,g,k),device="cuda")
    h,x,y,v=map(load,("history","pilot","answer","extra"))
    z=s.fit(g,h)
    pol=op.policies(g,z,x)
    _,xx,w,sc=op.infer(g,-1,z,x)
    for j in range(3):
        high,low,base,pooled=op.lossrisk(g,j,xx,w["Adaptive"],sc,parts=True)
        torch.testing.assert_close(low,pol["Known"][...,j])
        print("risk",i,j,*[float((k/base).mean())for k in (low,pooled,high)],flush=True)
    rules=mix(g,pol)
    rules.update({k:pol[k]for k in ("Adaptive","Present","NoPast","NoTime","Average","Known")})
    for j in range(3):
        rules["Layout"+str(j)]=-(torch.arange(3,device=x.device)==j).double().expand_as(pol["Adaptive"])
    fields=[]
    for j in range(3):
        m,signal=op.recover(g,j,z,torch.cat([x,v[:,:,j]],-1))
        spread,amb,var,strength,trust=signal.unbind(-1)
        m["Tempered"]=m["Adaptive"]*strength[...,None]+m["Broad"]*(1.-strength[...,None])
        m["Split"]=m["Adaptive"]*(.25+.75*strength[...,None])+m["Broad"]*(.75-.75*strength[...,None])
        m["Blend"]=m["NoPast"]*(.25+.75*strength[...,None])+m["Broad"]*(.75-.75*strength[...,None])
        m["GapPower"]=m["Adaptive"]if g==14 else m["Broad"]
        fields.append(m)
    y=s.center(y)
    den=s.rms(y).sum()
    names=("Adaptive","Present","NoPast","NoTime","Broad","Tempered","Split","Blend","GapPower","Sqrt")
    print(p,g,*names,flush=True)
    for name,v in rules.items():
        j=v.argmin(-1,True)
        def val(k):
            f=torch.stack([m[k]for m in fields],2)
            return round(float(s.rms(f-y[:,:,None]).gather(2,j).sum()/den),6)
        print("dev",name,torch.bincount(j.flatten(),minlength=3).tolist(),*[val(k)for k in names],flush=True)
    print("end",i,flush=True)


if __name__=="__main__":
    job,i,path=sys.argv[1:]
    run(Path(path),int(i))
