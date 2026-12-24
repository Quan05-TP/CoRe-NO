"""Fixed historical pilot and extended observation space. No label access."""
import numpy as np
PILOT=16
HISTORICAL=[[8,4,0],[11,4,0],[8,15,0],[11,15,0],[4,9,0],[4,10,0],[15,9,0],[15,10,0],[8,4,-1],[11,4,-1],[8,15,-1],[11,15,-1],[4,9,-1],[4,10,-1],[15,9,-1],[15,10,-1],[9,4,0],[10,4,0],[9,15,0],[10,15,0],[4,7,0],[4,12,0],[15,7,0],[15,12,0],[9,4,-1],[10,4,-1],[9,15,-1],[10,15,-1],[4,7,-1],[4,12,-1],[15,7,-1],[15,12,-1],[8,4,-4],[9,4,-4],[10,4,-4],[11,4,-4],[8,15,-4],[9,15,-4],[10,15,-4],[11,15,-4],[4,7,-4],[4,9,-4],[4,10,-4],[4,12,-4],[15,7,-4],[15,9,-4],[15,10,-4],[15,12,-4],[8,4,-8],[9,4,-8],[10,4,-8],[11,4,-8],[8,15,-8],[9,15,-8],[10,15,-8],[11,15,-8],[4,7,-8],[4,9,-8],[4,10,-8],[4,12,-8],[15,7,-8],[15,9,-8],[15,10,-8],[15,12,-8],[8,4,-12],[9,4,-12],[10,4,-12],[11,4,-12],[8,15,-12],[9,15,-12],[10,15,-12],[11,15,-12],[4,7,-12],[4,9,-12],[4,10,-12],[8,3,0],[9,3,0],[10,3,0],[11,3,0],[8,16,0],[9,16,0],[10,16,0],[11,16,0],[8,3,-1],[9,3,-1],[10,3,-1],[11,3,-1],[8,16,-1],[9,16,-1],[10,16,-1],[11,16,-1],[8,4,-2],[8,3,-2],[9,4,-2],[9,3,-2],[10,4,-2],[10,3,-2],[11,4,-2],[11,3,-2],[8,15,-2],[8,16,-2],[9,15,-2],[9,16,-2],[10,15,-2],[10,16,-2],[11,15,-2],[11,16,-2],[8,4,-3],[8,3,-3],[9,4,-3],[9,3,-3],[10,4,-3],[10,3,-3],[11,4,-3],[11,3,-3],[8,15,-3],[8,16,-3],[9,15,-3],[9,16,-3],[10,15,-3],[10,16,-3],[11,15,-3],[11,16,-3],[8,3,-4]]


def geometry():
    return np.asarray(HISTORICAL).T


def sites():
    # Center outward on both axes. Current, history, and a second
    # layer of receivers. First 124 are preserved in the exact order
    # used by the two earlier policies.
    grid=list(map(tuple,np.column_stack(geometry())))
    legacy=list(grid)
    seen=set(grid)
    def include(i,j,t):
        if (i,j,t)not in seen:
            grid.append((i,j,t))
            seen.add((i,j,t))
    for r in (4,2):
        for t in range(0,-13,-1):
            for a in range(5,15,1 if r==4 else 2):
                for j in (r,19-r):
                    include(a,j,t)
                    include(j,a,t)
    v=np.array(grid)
    if not np.array_equal(v[:len(legacy)],legacy):
        raise ValueError("reordered")
    check(v,len(v))
    return v


def check(grid,size=75):
    if grid.shape!=(size,3) or len(np.unique(grid,axis=0))!=size:
        raise ValueError("distinct points")
    i,j,t=grid.T
    if np.min(grid[:,:2])<0 or np.max(grid[:,:2])>19 or np.any(t>0)or np.any(t<-12):
        raise ValueError("origin")
    if np.any((i>=5)&(i<15)&(j>=5)&(j<15)):
        raise ValueError("visibility")
    if not np.array_equal(grid[:PILOT],np.column_stack(geometry())[:PILOT]):
        raise ValueError("pilot")
    return True
