from relay34 import wave_kernel as K
import time,numpy as np
from aperture32 import gaussian as G,data as D
from threadpoolctl import threadpool_limits


def run(d34,d32):
 with threadpool_limits(1):
  cols=[(k,(x[:,D.FIXED],y))for k,(x,y),g in G.released(d32)]
  for k in ("Layer","Gauss","path","eddy","periodic"):
     with np.load(d34/(k+"Check.npz")) as s:
         a=s["values"].reshape(-1,235)
         cols.append((k,(a[::4,:75],a[::4,75+D.I.CORE])))
  labels=[k for k,_ in cols]
  x=np.concatenate([x for k,(x,y) in cols])
  offsets=np.cumsum([len(x) for k,(x,y)in cols])
  print(*labels,flush=True)
  stack=[]
  rows=[]
  saved={}
  for name in ("Spherical","Circular","Directed","Drift","Periodic"):
     t=time.perf_counter()
     bank=K.fit(name)
     f=time.perf_counter()
     p=K.read(x,bank)
     u=time.perf_counter()
     z=[G.stats(y,w[:,:16])for w,(k,(v,y))in zip(np.split(p,offsets[:-1]),cols)]
     print(name,round(u-t,3),*[round(m["skill"],2)for m in z],flush=True)
     rows.extend(dict(model=name,panel=k,fit=f-t,test=u-f,**s)for k,s in zip(labels,z))
     saved[name]=p
     stack.append(p)
  a=np.stack(stack,1)
  for count in (4,5):
     logits=a[:,:count,16]
     w=np.exp(logits-K.logsumexp(logits,axis=1,keepdims=True))
     p=(w[:,None]@a[:,:count,:16])[:,0]
     z=[G.stats(y,w[:,:16])for w,(k,(v,y))in zip(np.split(p,offsets[:-1]),cols)]
     print('mix',count,*[round(m["skill"],2)for m in z],flush=True)
     rows.extend(dict(model="Mix"+str(count),panel=k,fit=0,test=0,**s)for k,s in zip(labels,z))
  G.save(d34/"kernel.csv",rows)
  np.savez(d34/"kernels.npz",**saved)
