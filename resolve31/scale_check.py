"""Sensitivity of the development checkpoints to affine measurements."""
import torch
from escape30 import stage,curriculum,laws
from . import plan as A,staging as S,pilot as P,explore as E,transfer as U,development


@torch.no_grad()
def probe(folder,n=48,choices=(("plates","LiftNative"),("full","LiftNative"),("full","Lift")),seeds=P.SEEDS):
    torch.set_num_threads(1)
    with curriculum.exact():
        (x,y,h),_,(v,t,q),grid=E.examples(folder)
        j=torch.cat([torch.where(grid==i)[0][:n] for i in grid.unique(sorted=True)])
        v,t,grid=v[j],t[j],grid[j]
        del q
        ix=grid.unique(sorted=True).tolist()
        print("sizes",n,len(t),ix,A.UNITS,flush=True)
        raw=laws.make(A.MODE,"cuda",samples=(65536,32768),cheap=True)
        bank=(raw,S.atlas.prepare(*development.read(folder,"memory")),
              S.carrier.init(A.MODE,"cuda"),E.dictionary(folder))
        w=torch.cat([v*a+b for a,b in A.UNITS])
        c=S.context(w,bank)
        for scene,key in choices:
            for seed in seeds:
                net=P.restore(folder/scene,seed,key)
                f=stage.fields(net,x)[2]
                lib=U.fit(f,h,y,U.MODE)
                g=stage.fields(net,w)[2]
                z=U.run(g,c,lib)[0]
                for tag,p in (("raw",z),("network",g[0])):
                    z0=p[:len(t)].double()
                    for (a,b),pred in zip(A.UNITS,p.chunk(len(A.UNITS))):
                        est=pred.double()/a
                        def means(u):
                            return [round(float(u[grid==k].mean()/t[grid==k].norm(dim=1).mean()),6) for k in ix]
                        print("unit",scene,key,seed,tag,a,b,
                            means((est-t).norm(dim=1)),means((est-z0).norm(dim=1)),flush=True)
