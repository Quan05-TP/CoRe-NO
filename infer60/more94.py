"""After profile94, complete all remaining views of each development system."""
from pathlib import Path
import torch,sys,time,numpy as np
from infer60 import opened80 as dev,state94 as s
from infer60.registry import save,ar
from reach53.budget import configure
i=int(sys.argv[1])
configure()
start=time.time()
with torch.no_grad():
 for j,(n,d,g,h,q,y) in enumerate(dev.studies(Path("."),(14,4),"cuda")):
    if j%4!=i or len(h)<=24:continue
    parts=[]
    for a,b in zip(h[24:].split(2),q[24:].split(2)):
        f,t=s.read(a,b,g,2)
        parts.append((f.cpu(),t.cpu()))
        if len(parts)%10==0:print("step",n,g,len(parts),round(time.time()-start,1),flush=True)
    z,v=map(torch.cat,zip(*parts))
    pred,X=s.grade(z,v)
    prefix=Path("more94a")/f"{n}{g}.npz"
    sha=save(prefix,z=z.numpy(),v=v.numpy(),pred=pred.numpy(),diagnostics=X.numpy())
    ar.put(prefix.with_suffix(".json"),dict(sha=sha,name=n,gap=g,labels=s.NAMES,n=len(h)-24))
    print("ready",n,g,len(h)-24,round(time.time()-start,2),flush=True)
print("end",i,flush=True)
