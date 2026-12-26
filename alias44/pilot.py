"""Counterfactual evaluation on 9,536 development histories only."""
from pathlib import Path
import time
import torch
import numpy as np
from design43 import screen as S,transport as Tr,designs as D
from . import response as V,trials as T,operator_bank as B


def run(d43,d44,seed):
 torch.set_num_threads(1)
 torch.backends.cuda.matmul.allow_tf32=False
 torch.backends.cudnn.allow_tf32=False
 bank=S.E.bank(d43,"cuda")
 dev=T.test_bank()
 source=S.E.sample(d43,"cuda")[0]
 my=torch.tensor(np.r_[dev,source],device="cuda")
 net,meta,states=S.C.fit(lambda:V.Reader(bank,strength=1.),bank,seed,limit=48.,fixed=8192,
                         lr=.00054,quantum=128,maximum=65536,device="cuda")
 print("charge",meta["used"],meta["init"],flush=True)
 net.load_state_dict(states["fixed"])
 net.eval()
 def assess(x):
  a=x[:,:67]
  mp={}
  for j in range(4):
   u=a.new_full((len(x),),j,dtype=torch.long)
   z=x[:,67:355].gather(1,net.sensor.plan[u])
   y,_,r=V.U.Reader.estimate(net,a,z,u)
   g=torch.cat([a,z],1)
   h=B.solve(g,u,net.arms)
   w=B.solve(g,u,net.flow,2.)
   l,b,s=net.witness.odds(a)
   for k in ("Learned","Raw","Likelihood","OnlyWave","Spectrum","Sweeping","NoFlow","NoWave","NoCensor","NegPhase","HighBand","Allow","Close","Reverberant","Resonant","Calm","Amplify"):
    # Historical "Learned" included a second censor. "NoCensor"
    # won the development check and is the final "Learned".
    rule={"Learned":"Censor","NoCensor":"Learned"}.get(k,k)
    v=V.combine(g,y,r,b,h,w,rule)[0]
    if k in ("NoWave","NoFlow","NegPhase"):
     v=v*torch.sigmoid((.12-h[2][:,1:2]*w[2][:,1:2])*50.)
    e=torch.linalg.vector_norm(v-x[:,355:],dim=1)
    mp.setdefault(k,[]).append(e)
  out={k:torch.stack(y,1)for k,y in mp.items()}
  net.strength=0.
  first=net.decide(a)
  r2=[]
  for j in range(2):
   u=a.new_full((len(x),),j,dtype=torch.long)
   f=x[:,67:355].gather(1,net.sensor.plan[2*u,:4])
   r2.append(net.second(a,u,f))
  encoded=torch.cat([first[:,:1],*r2],1)
  for rule in ('full','known','within','amplified'):
   net.acquisition=rule
   net.strength=1.
   y=net.decide(a)
   s2=[]
   for j in range(2):
    u=a.new_full((len(x),),j,dtype=torch.long)
    f=x[:,67:355].gather(1,net.sensor.plan[2*u,:4])
    s2.append(net.second(a,u,f))
   out[rule]=torch.cat([y[:,:1],*s2],1)-encoded
  out["action"]=encoded
  out["zero"]=torch.linalg.vector_norm(x[:,355:],dim=1)
  return out
 with torch.no_grad():
  for arm in ('fixed','time'):
   net.load_state_dict(states[arm])
   net.eval()
   t=time.time()
   items=[assess(h)for h in my.split(384)]
   parts={k:torch.cat([item[k]for item in items]).cpu().numpy()for k in items[0]}
   assert all(np.isfinite(s).all()for s in parts.values())
   np.savez(d44/('potential'+arm+str(seed)+'.npz'),**parts)
   print(arm,'elapsed',time.time()-t,flush=True)



def plan(d,rule,beta):
 x=d["action"]+d[rule]*beta
 a=(x[:,0]>0.).astype(int)
 j=2*a+(x[np.arange(len(a)),a+1]<0.).astype(int)
 return j
def evaluate(d,rule,beta,k,j=None):
 if j is None:j=plan(d,rule,beta)
 s=np.r_[np.arange(0,2048,256),np.arange(2048,9536,576)]
 u=d[k][np.arange(len(j)),j]
 val=np.add.reduceat(u.astype(float),s)/np.add.reduceat(d['zero'].astype(float),s)
 score=[a.mean() for a in [val[:4],val[4:6],val[6:8],val[8:11],val[11:14],val[14:18],val[18:]]]
 return val,np.array(score)
seeds=(43537,43541,43543)
policies=[('full',s)for s in (0.,.35,1.,3.,10.)]+[(r,v)for r in ('known','within','amplified')for v in (.35,1.,3.)]
def aggregates(clock,d44):
 vals=[]
 keys=[]
 for s in seeds:
  with np.load(d44/f"potential{clock}{s}.npz")as d: a={k:d[k]for k in d}
  rows=[]
  for h in [0,1,2,3]:
   rows.append(("forced",h,"Learned",np.full(9536,h)))
  for r,v in policies:
   j=plan(a,r,v)
   for k in a:
    if k in ("action","zero","full","known","within","amplified"):continue
    rows.append((r,v,k,j))
  if not keys:keys=[r[:3]for r in rows]
  assert keys==[r[:3] for r in rows]
  now=[]
  orig=plan(a,"full",0.)
  for r,v,k,j in rows:
   e,g=evaluate(a,r,v,k,j)
   a1=(orig//2!=j//2).mean()
   a2=((orig//2==j//2)&(orig!=j)).mean()
   now.append(np.r_[e,g,g.mean(),a1,a2])
  vals.append(now)
 return keys,np.array(vals)


def save(dest,path):
 import csv
 with path.open("w",newline="")as f:
  h=csv.writer(f,lineterminator="\n")
  h.writerow(["clock","seed","policy","coefficient","variant",
              "longImage","shortImage","longDiffuse","shortDiffuse",
              "moving","ridge","renewed","renewedRidge",
              *["block"+str(i)for i in range(13)],
              "wave","translation","independent","rolls","pulse","swept",
              "delay","macro","switchFirst","switchSecondOnly"])
  for a in ("fixed","time"):
   keys,v=aggregates(a,dest)
   for i,seed in enumerate(seeds):
    for key,row in zip(keys,v[i]):h.writerow([a,seed,*key,*map(lambda t:format(t,".9g"),row)])


if __name__=="__main__":
 import sys
 d43,d44=map(Path,sys.argv[1:3])
 d44.mkdir(exist_ok=True,parents=True)
 if len(sys.argv)==4:run(d43,d44,int(sys.argv[3]))
 else:save(d44,d44/"potential.csv")
