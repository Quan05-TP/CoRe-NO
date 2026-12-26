"""Search without field values for measurable cross and within-output lags."""
from numba import njit
import numpy as np
from interval46.geometry import CORE,points


def available(strict):
    a=range(3,17)if strict else range(0,20)
    return [(x,y)for x in a for y in a if max(abs(2*x-19),abs(2*y-19))>=11
            and (not strict or max(abs(2*x-19),abs(2*y-19))==11 or
                 (x in (3,16)and y in (9,10))or (y in (3,16)and x in range(8,12)))]


def lag(a,b):
    x=np.asarray(a)[:,None]-np.asarray(b)[None]
    return (x[:,:,0]+19)*39+(x[:,:,1]+19)


@njit
def cost(current,h,p,q,r,redundancy):
    for i in current:
        for j in current:h[p[i,j]]+=1
    mis=0
    red=0
    exact=0
    for i in current:
        for a in range(16):
            n=h[q[a,i]]
            if n==0:mis+=1
            elif n==1:red+=1
            elif n>=3:exact+=min(n,4)
    missing=0
    for j in r:
        if h[j]==0:missing+=1
    for i in current:
        for j in current:h[p[i,j]]=0
    return (float(mis)+1.5*missing+redundancy*(red-.02*exact),mis,missing,red)


@njit
def solve(seed,cycles,steps,n,cross,q,r,initial,red):
    np.random.seed(seed)
    h=np.zeros(39**2,np.int32)
    cur=np.empty(n,np.int32)
    cur[:25]=initial
    c=25
    for i in range(n):
        if i not in initial:
            cur[c]=i
            c+=1
    best=cur.copy()
    value=cost(cur[:25],h,cross,q,r,red)
    top=value
    for j in range(cycles):
        for t in range(steps):
            i=np.random.randint(25)
            k=np.random.randint(25,n)
            cur[i],cur[k]=cur[k],cur[i]
            alt=cost(cur[:25],h,cross,q,r,red)
            temp=10.*(.001**(t/steps))
            if alt[0]-value[0]<-temp*np.log(np.random.random()):
                value=alt
                if alt[0]<top[0]:
                    top=value
                    best=cur.copy()
            else:cur[i],cur[k]=cur[k],cur[i]
    return top,best[:25]


def run(seed,strict=True,redundancy=.006,cycles=6,steps=30000):
    pool=available(strict)
    assert len(pool)==(56 if strict else 300)
    initial=np.array([pool.index(x) for x in points("Cover")])
    v,w=solve(seed,cycles,steps,len(pool),lag(pool,pool),lag(CORE,pool),
            np.unique(lag(CORE,CORE)),initial,redundancy)
    pts=sorted(pool[i]for i in w)
    assert len(set(pts))==25
    return v,pts


if __name__=="__main__":
    for strict in (True,False):
        for r in (.006,.06,.28):
            v,w=min(run(47442+i,strict,r)for i in range(5))
            print(strict,r,v,w,flush=True)
