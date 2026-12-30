"""Development checks on H74 only."""
from pathlib import Path
import sys,torch
from . import operator75 as a, pilot75 as b, shell75 as s, counter75 as c
from reach53.budget import configure

@torch.no_grad()
def run(home,i):
    configure()
    dev="cuda"
    g=(14,4)[i//2]
    p=b.db.SIM[i%2]
    book=b.old.card(home,"field",b.KEY)[0]
    def fetch(k):return torch.as_tensor(b.db.data(home,"field",book,p,1,g,k),device=dev)
    h,x,y,v=map(fetch,("history","pilot","answer","extra"))
    z=s.fit(g,h)
    scores=a.policies(g,z,x)
    pol=scores["Adaptive"]
    known,remain,mc,root=c.plans(g,z,x)
    torch.testing.assert_close(known,scores["Known"])
    print("marginal",p,g,*[round(float((r/(pol+1.e-28)).mean()),5)for r in (known,remain,mc)],flush=True)
    fields=[a.recover(g,j,z,torch.cat([x,v[:,:,j]],-1))for j in range(3)]
    y=s.center(y)
    den=s.rms(y).sum()
    for name,rule in [("Shared",pol),("Known",known),("Reprice",known+remain),
        ("Model",mc+remain),("Root",root),("Mix",.5*(pol+known+remain)),
        ("Robust",torch.minimum(pol,known+remain)),("Gap",known+(1. if g==14 else .1)*remain)]:
        j=rule.argmin(-1,True)
        def value(k):
            q=torch.stack([t[0][k]for t in fields],2)
            return round(float(s.rms(q-y[:,:,None]).gather(2,j).sum()/den),6)
        print("trial",name,torch.bincount(j.flatten(),minlength=3).tolist(),
              *[value(k)for k in ("Adaptive","NoPast","Broad","Median","Sqrt")],flush=True)
    print("end",i,flush=True)


if __name__=="__main__":
    job,i,path=sys.argv[1:]
    run(Path(path),int(i))
