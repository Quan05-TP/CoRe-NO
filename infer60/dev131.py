"""Transfer of local propagation shapes under fixed observation budget."""
import sys,time,torch
from pathlib import Path
from . import opened80 as dev,shapes131 as op,data122 as d,prior119 as base
from .registry import ar,table,save
from .design80 import ctr,rms


@torch.no_grad()
def run(root,home,i,n):
    torch.set_num_threads(1)
    start=time.time()
    notes=[]
    groups=[]
    for j,(p,_,g,h,q,y)in enumerate(dev.studies(home,device="cpu",choose=d.REAL+d.CHALLENGE)):
        if j%n!=i:continue
        pred,stats=op.run(q,g,chunk=16)
        u=op.run(q[:3,:1],g,chunk=1)[0]
        z=op.run(-q[:3,:1]*2.,g,chunk=1)[0]
        scale=rms(ctr(y.double())).mean().clamp_min(1.e-25)
        assert ((z+2.*u).abs().max()/scale)<1.e-6
        error=((u-pred[:3,:1]).abs().max()/scale).item()
        a=base.read(home/"prior119a",p,g,0)[:,20:]
        choices=("Origin","Screen","Weak","Trust")
        mix=torch.stack([a]+[a+(pred[:,:,0]-a)*stats[...,t,None]for t in (5,4,13)],2)
        cases=dev.ratios(torch.cat((pred,mix),2),y,True)
        assert len(cases)==len(op.NAME)+len(choices)
        for key,v in zip(op.NAME+choices,cases):
            notes.append(dict(panel=p,gap=g,model=key,error=v))
        w=rms(ctr(y.double()))
        weight=w/w.sum()
        fields=(stats*weight[...,None]).sum((0,1))
        groups.append(dict(panel=p,gap=g,batch=error,**dict(zip(op.INFO,fields.tolist()))))
        f=root/f"{p}_{g}.npz"
        key=save(f,pred=pred.numpy(),stats=stats.numpy())
        ar.put(f.with_suffix(".json"),dict(sha=key,n=q.size(0),t=q.size(1),gap=g))
        print(p,g,len(q),op.bank(g,"cpu").n,round(time.time()-start,2),
              *[round(v,5)for v in (cases[0],*cases[-4:])],round(float(fields[5]),4),flush=True)
    table(root/f"measure{i}.csv",notes)
    table(root/f"gate{i}.csv",groups)
    print("end",i,round(time.time()-start,1),flush=True)


if __name__=="__main__":
    path,home,i,t=sys.argv[1:]
    run(Path(path),Path(home),int(i),int(t))
