"""Old-study tests of per-band signed support. All answers stay on GPFS."""
from pathlib import Path
import sys,time,torch,numpy as np
from . import isolate121 as m,prior119 as ref,dev105 as old,resolve_dev88 as d
from . import opened80 as studies
from .registry import table,ar,save


@torch.no_grad()
def run(home,root,i,total):
    torch.set_num_threads(1)
    start=time.time()
    options=[]
    profiles=[]
    records=[]
    for j,(n,g,args,dc,y)in enumerate(d.setup(home)):
        if j%total!=i:continue
        x,_,linear,front,_,spec=args
        kern,detail=d.tensors(home/"spectral102a"/f"{n}{g}.npz","pred","diag")
        unit=x[1][:,20:]
        view=m.license(*old.load(home,n,g),unit,g)
        target=m.ctr(y)
        for slot in range(8):
            a=ref.read(home/"prior119a",n,g,slot)
            ps,info=m.bases(x,g,linear,front,spec,kern,detail,a)
            baseline=ps[:,:,0]
            response,signals=m.apply(baseline,view)
            ordinary=studies.ratios(ps,y,True)
            full=studies.ratios(response,y,True)
            # Also report the same common transfer applied to every base.
            other=torch.stack([m.apply(t,view,True)for t in ps.unbind(2)],2)
            torch.testing.assert_close(other[:,:,0],response[:,:,0])
            fused=studies.ratios(other,y,True)
            for k,r in enumerate(m.SPACE):
                options.append(dict(panel=n,gap=g,slot=slot,option=r,error=ordinary[k],final=fused[k]))
            for k,r in enumerate(m.STATES):records.append(dict(panel=n,gap=g,slot=slot,option=r,error=full[k]))
            pred=response[:,:,0]
            tm=torch.linalg.vector_norm(target,dim=-1)/4.
            wm=tm/tm.sum()
            risk=m.rms(target-pred)
            initial=m.rms(target-baseline)
            achieve=(initial.square()-risk.square())/unit.square()
            moved=signals[...,9]>1.e-4
            margin=signals[...,8]
            def mass(b):return float((wm*b).sum())
            profiles.append(dict(panel=n,gap=g,slot=slot,fraction=float(moved.double().mean()),
                active=mass(moved),worse=mass(moved&(risk>initial)),violate=mass(moved&(achieve<margin-1.e-9)),
                delta=float(((initial-risk)*moved).sum()/tm.sum()),
                **{v:float((wm*signals[...,k]).sum())for k,v in enumerate(m.CHECKS)}))
        print(n,g,len(records),round(time.time()-start,2),flush=True)
    for label,rows in (("state",records),("base",options),("transfer",profiles)):
        table(root/f"{label}{i}.csv",rows)
    print("end",i,flush=True)


if __name__=="__main__":
    job,path,i,n=sys.argv[1:]
    run(Path(path),Path(job),int(i),int(n))
