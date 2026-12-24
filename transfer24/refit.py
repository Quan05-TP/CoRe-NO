"""Transfer a fitted wave pulse to a finer grid without changing the data.

The approximation N=40 produces initial hypotheses only. Here the
reference is a strong N=80 solver using the same unknown fields and
prior. Starting from the same two fits, try a limited and a full
readjustment. Store the refined response, numerical tangent response,
its four-step profile and all costs. No test targets or other episodes.
"""
from pathlib import Path
import json,sys,time
import numpy as np
from scipy.optimize import minimize
from . import tangents as T
from . import front as F
from . import response as R
I,U,P,B,A = T.I,T.U,T.P,T.B,T.A
N = 80
STEPS = 24
BATCH = 16
STOCK = {"dev":384,"fit":2304,"cal":384,"check":256}


def solve(x,p,mode,base,layer,k,n=N,steps=STEPS,strength=.0015):
    margin = 1.1 if layer else 2.35
    box = [(margin,20.-margin),(margin,20.-margin),(.52,1.8)]*k+[(-2.2,2.2)]
    box += [(-2.8,2.8)]*(len(p)-1-k*3)
    grid = I.plan(mode)
    cut = 18 if layer else 13
    m = int(np.ceil(n/20*(1.03 if layer else 1.65)/.52))
    power = float(x@x)+1.e-10
    def evaluate(z,save=False):
        u,c,back = I.latent(z,base,layer,k,n)
        value,trace = U.march(u,c,m,cut,grid,True)
        diff = value[:75]-x
        cost = diff@diff/power
        extra = z[3*k:]
        penalty = float(extra@extra)
        if save:
            b = n//20
            y = trace[1+(cut+np.arange(-2,3))*m,8*b:12*b,5*b:15*b]
            rays = np.diff(y.reshape(5,4,b,10,b).mean(axis=(2,4)),axis=0).reshape(-1)
            if not np.allclose(rays[A.CORE],value[75:],atol=1.e-9):
                raise ArithmeticError("readout")
            return value,rays,cost,penalty
        g,w = U.adjoint(c,m,cut,grid[:75],trace,diff)
        grad = back(g,w)/power
        grad[3*k:] += strength*extra
        return .5*(cost+strength*penalty),grad
    z0 = evaluate(p,True)
    result = minimize(evaluate,p,method="L-BFGS-B",jac=True,bounds=box,options=dict(
        maxiter=steps,maxfun=2*steps,ftol=1.e-10,gtol=1.e-6))
    z1 = evaluate(result.x,True)
    if z1[2]+strength*z1[3]>z0[2]+strength*z0[3]+1.e-8:
        raise ArithmeticError("poor termination")
    return z0,z1,result.nfev


def process(x,o,mode):
    x = np.ascontiguousarray(x,dtype=float)
    rank,info = T.starts(x,o,mode)
    def blank(*s):
        return np.zeros((*rank.shape,*s))
    origin,delta,jac,latent = blank(91),blank(91),blank(T.MAXK,91),blank(T.MAXK)
    error,profile,ids = blank(2),blank(160),blank(2)
    value,rays,objective,cost = blank(2,91),blank(2,160),blank(2,2),blank()
    for j,r in enumerate(rank):
        for t,h in enumerate(r):
            row = o["fit"][j,h]
            vector,dist,resid = T.proposed(x[j],mode,j,t,info,row)
            layer,b,k = row[0]==0,row[2],int(row[6])
            y,u,m = T.jacobian(vector,mode,b,layer,k)
            p,q,nf = solve(x[j],vector,mode,b,layer,k)
            origin[j,t] = y
            delta[j,t] = p[0]-y
            jac[j,t,:len(m)] = m
            latent[j,t,:len(m)] = vector
            error[j,t] = [dist,resid]
            ids[j,t] = [k,len(m)]
            profile[j,t] = u
            for l,v in enumerate((p,q)):
                value[j,t,l] = v[0]
                rays[j,t,l] = v[1]
                objective[j,t,l] = v[2:]
            cost[j,t] = nf
    return dict(origin=origin,mesh=delta,jac=jac,latent=latent,error=error,
                rank=rank,path=profile,dims=ids.astype(int),value=value,rays=rays,
                objective=objective,nfev=cost)


def save(p,q,o,mode):
    start = time.process_time()
    h = process(q,o,mode)
    cpu = time.process_time()-start
    if not all(np.isfinite(w).all() for w in h.values()):
        raise FloatingPointError("refinement")
    temp = p.with_suffix(".part.npz")
    np.savez(temp,**h,input=P.digest(q),source=P.digest(o["fit"]),grid=N,steps=STEPS,mode=mode,cpu=cpu)
    temp.replace(p)


def load(p,q,o,mode,full=True):
    with np.load(p,allow_pickle=False)as u:
        if (str(u["input"])!=P.digest(q) or str(u["source"])!=P.digest(o["fit"])
                or int(u["steps"])!=STEPS or int(u["grid"])!=N or str(u["mode"])!=mode):
            raise ValueError("alignment")
        w = {k:u[k]for k in u.files if u[k].ndim>0}if full else None
        return w,float(u["cpu"])


def sample(root,mode,fold):
    return R.stored(root,mode,fold,STOCK[fold])


def batch(root,mode,fold,offset=0,stride=1,count=None):
    x,o,z,ids = sample(root,mode,fold)
    base = root/"refit"/mode/fold
    base.mkdir(parents=True,exist_ok=True)
    if count is None:
        count = len(x)
    tic = time.perf_counter()
    for i in range(BATCH*offset,count,BATCH*stride):
        s = slice(i,i+BATCH)
        p = base/f"block{i:05d}.npz"
        r = {k:v[s] for k,v in o.items()}
        if not p.exists():
            save(p,x[s],r,mode)
        _,c = load(p,x[s],r,mode,False)
        print("done",mode,fold,i+BATCH,round(c,2),round(time.perf_counter()-tic,2),flush=True)


def read(root,mode,fold,count=None):
    x,o,z,ids = sample(root,mode,fold)
    if count is None:
        count = len(x)
    values = []
    costs = []
    for i in range(0,count,BATCH):
        s = slice(i,i+BATCH)
        p = root/"refit"/mode/fold/f"block{i:05d}.npz"
        r = {k:v[s]for k,v in o.items()}
        w,t = load(p,x[s],r,mode)
        values.append(w)
        costs.append(t)
    pick = {k:v[:count]for k,v in o.items()}
    return x[:count],pick,z[:count],{k:np.concatenate([w[k]for w in values])for k in values[0]},sum(costs)


def report(root,mode,fold,count):
    x,o,z,w,cpu = read(root,mode,fold,count)
    a,d = T.source_geometry(w,x.astype(float))
    a["FineOpt"] = w["value"][:,:,1,75:]
    a["FineReplay"] = w["value"][:,:,0,75:]
    y = z[:,A.CORE]
    print(mode,fold,len(y),round(cpu,1),"replay",np.abs(w["error"]).max((0,1)))
    for name,q in a.items():
        v = q.mean(1)
        def score(k): return B.status(y[k],v[k])["gain"]
        print(mode,name,*np.round([score(slice(None)),score(slice(0,None,2)),score(slice(1,None,2))],4))
    print("residual",np.mean(w["objective"][...,0],(0,1)),flush=True)


if __name__=="__main__":
    root,mode,action = Path(sys.argv[1]),sys.argv[2],sys.argv[3]
    for req in sys.argv[4:]:
        fold,t = req.split("=")
        if action=="report":
            report(root,mode,fold,int(t))
        elif action=="fit":
            batch(root,mode,fold,count=int(t))
        else:
            raise ValueError(action)
