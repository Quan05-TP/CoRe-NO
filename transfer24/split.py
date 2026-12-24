"""A local test for hidden excitation multiplicity in an ill-conditioned fit.

Two nearby pulses can have almost the same trace as one wide pulse.
Fit each support both joined and split along several directions.
Proposals depend only on fitted source parameters and exterior data.
"""
from pathlib import Path
import time,sys
import numpy as np
from . import beam as M
B,E,R = M.B,M.E,M.R


def slides(row,count=6):
    k = int(row[2])
    pos = row[3:3+3*k].reshape(k,3)
    if k not in (2,3):
        raise ValueError(k)
    for j in range(k):
        other = np.delete(pos,j,0)
        if k==3:
            i = np.argmin(((other[:,:2]-pos[j,:2])**2).sum(1))
            # Preserve center of mass and area under the local patch.
            pair = np.row_stack([pos[j],other[i]])
            weight = pair[:,2]**2
            u = np.average(pair,axis=0,weights=weight)
            u[2] = np.sqrt(weight.sum())
            remain = other[1-i]
        else:
            u = pos[j]
            remain = other[0]
        for theta in np.arange(count)*np.pi/count:
            for radius in (.56,1.04,1.65):
                d = np.r_[np.cos(theta),np.sin(theta)]*radius*u[2]
                spread = max(1.4,u[2]/np.sqrt(2.))
                f = np.r_[u[:2]+d,spread]
                h = np.r_[u[:2]-d,spread]
                yield np.row_stack([remain,f,h])


def recover(x,mode,row):
    rows = np.stack(list(slides(row)))
    candidates = [row]
    for j in range(0,len(rows),6):
        pos = rows[j:j+6]
        q = np.broadcast_to(x,(len(pos),75))
        y,p,e,g = E.joint(q,pos,np.full(len(pos),row[12]),mode,steps=28,
                          damping=row[13],fit_drag=True)
        err = e/max(1.e-15,x@x)
        candidates.extend(np.column_stack([err,g,np.full(len(pos),3),p,y[:,75:]]))
        if np.min(err)<1.e-8:
            break
    v = np.stack(candidates)
    return v[v[:,0].argmin()],v


def try_all(x,mode,row,maxpasses=3):
    values = [row]
    if row[0]>1.e-7:
        row,u = M.rerun(x,mode,row)
        values.extend(u[1:])
    if row[0]>1.e-7 and maxpasses>=2:
        row,u = recover(x,mode,row)
        values.extend(u[1:])
    if row[0]>1.e-7 and maxpasses>=3:
        row,u = M.rerun(x,mode,row,levels=30,limit=6,starts=56)
        values.extend(u[1:])
    return row,np.stack(values)



def diagnostic(work,root):
    from . import legacy
    x,y = legacy.history(work)
    for m in B.MODES:
        with np.load(root/f"beam_{m}.npz",allow_pickle=False)as f:
            initial = f["rows"]
        p = x[:,B.geometry(m)[1]].astype(float)
        z = y[:,-1,3:7,3:7].reshape(len(x),16)
        for split in (False,True):
            rows = initial.copy()
            for j in np.flatnonzero(rows[:,0]>1.e-7):
                r = rows[j]
                if split:
                    r,_ = recover(p[j],m,r)
                if r[0]>1.e-7:
                    r,_ = M.rerun(p[j],m,r,levels=30,limit=6,starts=56)
                rows[j] = r
            name = "split" if split else "wide"
            print(m,name,np.sum(rows[:,0]>1.e-7),B.status(z,rows[:,14:])["gain"],flush=True)
            if m==B.MODES[1] and split:
                np.savez(root/"branch3.npz",rows=rows)


if __name__=="__main__":
    diagnostic(Path(sys.argv[1]),Path(sys.argv[2]))
