from relay35 import study,guard,source as S
from reach33 import classical as C
from continuum25 import numerical as N
from aperture32 import gaussian as G
from threadpoolctl import threadpool_limits
import torch
import numpy as np
import json


def development(args,dest):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    dest.mkdir(exist_ok=True)
    bank=S.make(*args)
    names,j,x,y,g=S.select(S.lists(args,"Cal"),384)
    device="cuda"
    val=[(torch.tensor(x[j==i],device=device),torch.tensor(y[j==i][:,S.D.I.CORE],device=device))for i in range(len(names))]
    train=C.data(bank)
    xt=study.checks(args)
    tests=[(s,k,(x,y[:,S.D.I.CORE]),g)for s,k,(x,y),g in xt]
    with torch.no_grad(),threadpool_limits(1):
     for k,method in zip(N.NAMES,(N.ridge,N.nystrom,N.stack)):
      t=N.timestamp(device)
      m=method(train,val,guard.MODE)
      b=N.timestamp(device)
      rows=[]
      pred={}
      for s,key,info,p in C.assess(m,tests,device):
       rows.append(dict(model=k,split=s,panel=key,**info));pred[key]=p
      u=N.timestamp(device)
      print(k,round(b-t,3),round(u-b,3),*[round(v['skill'],3)for v in rows[:7]],flush=True)
      np.savez(dest/(k+'.npz'),**pred)
      G.save(dest/(k+'.csv'),rows)
      (dest/(k+'.json')).write_text(json.dumps(dict(prep=b-t,infer=u-b)))
      del m,pred
      torch.cuda.empty_cache()
