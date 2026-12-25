"""Full-track and reflection-balanced sensor controls."""
import numpy as np
import json
from . import data as D, design as B
from threadpoolctl import threadpool_limits


def reflect(g,k):
    s=np.array([19,19,0])
    return np.where(np.array([k&1,k&2,0])!=0,s-g,g)


def find(grid):
    return {tuple(v):i for i,v in enumerate(grid)}


def orbit(grid,length):
    p=find(grid)
    taken=set()
    groups=[]
    for v in grid:
        if v[2]!=0:continue
        sites=[reflect(v,k)for k in range(4)]
        if tuple(v) in taken:continue
        taken.update(tuple(k)for k in sites)
        q=[]
        for h in range(length):
            for point in sites:
                q.append(p.get(tuple(point-[0,0,h]),-1))
        if min(q)>=0:groups.append(q)
    return np.array(groups,dtype=int)


def blocks(source,length,key="Risk"):
    bank=B.Cond(source)
    candidates=orbit(D.GRID,length)
    assert len(candidates)>0
    # Start with 16 common measurements. Either add both early
    # observations to an existing pair or take an entire fresh track.
    while len(bank.locs)<72:
        allowed=[]
        for row in candidates:
            inc=np.setdiff1d(row,bank.locs)
            if len(inc)>0 and len(bank.locs)+len(inc)<=72:allowed.append(inc)
        if not allowed:break
        scores=[]
        a=bank.a
        # Score each group jointly, conditioning out all previously
        # selected measurements and all other members of the group.
        b=a[:,B.N:,B.N:]
        s=bank.energy()/bank.baseline
        for row in allowed:
            g=a[:,row]
            c=g[:,:,row]+bank.r[:,None,None]*np.eye(len(row))
            y=g[:,:,B.N:]
            term=y.transpose(0,2,1)@np.linalg.solve(c,y)
            u=(np.square(b-term).sum((1,2))/bank.baseline)
            if key=="Risk":score=bank.w@(s**3-u**3)
            elif key=="S":score=bank.w@(s-u)
            else:score=bank.w@np.trace(term,axis1=1,axis2=2)
            scores.append(score/len(row))
        chosen=allowed[int(np.argmax(scores))]
        for q in chosen:bank.accept(q)
    # Fill a symmetric residual of four measurements at a common time.
    while len(bank.locs)<72:
        scores=bank.utility(key)
        scores[bank.locs]=-np.inf
        group=orbit(D.GRID,1)
        whole=[]
        for p in group:
            for t in range(4):
                m=find(D.GRID)
                whole.append([m[tuple(D.GRID[j]-[0,0,t])]for j in p])
        choose=np.sum(scores[whole],axis=1)
        assert np.isfinite(np.max(choose))
        for j in whole[np.argmax(choose)]:bank.accept(j)
    # Use all three remaining readings and disclose the asymmetry.
    assert len(bank.locs)==72
    return bank.design(key)


def program(root,dest):
    with threadpool_limits(1):
        items=dict(B.scenarios(root))
        design={name:blocks(items,depth,key)for name,depth,key in
                (("Pairs",2,"Risk"),("Tracks",4,"Risk"),("TracksA",4,"A"),("TracksS",4,"S"))}
    r=(json.dumps({k:D.GRID[v].tolist()for k,v in design.items()},separators=(",",":"))+"\n").encode()
    if dest.exists():assert dest.read_bytes()==r
    else:dest.write_bytes(r)
    for k,v in design.items():
        pts=D.GRID[v[:72]]
        assert all(tuple(reflect(g,h))in find(pts)for h in range(4)for g in pts)
        print(k,"adjacent pairs",sum(tuple(p-[0,0,1])in find(D.GRID[v])for p in D.GRID[v]),
              "overlap",len(set(v)&set(D.FIXED)),flush=True)
