"""Compile sparse boundary-to-interior views. No body-force or full-field inputs."""
from __future__ import annotations
import hashlib
import numpy as np
from scipy.spatial import Delaunay, cKDTree
from .public_fetch import OLBC

LAYOUT={'PO':(16598,1120,1),'EL':(11786,1310,2)}


def column(h,path,i,j=0):
    a=h[path]
    return np.asarray(a[0 if len(a)==1 else i,0,j]).reshape(-1)


def boundary(h,i,n,c):
    """Encode D/N/Robin directly from the *boundary* groups only."""
    bc=np.zeros((n,c,3),'f4')
    seen=np.zeros((n,c),bool)
    for j in range(c):
        for typ in ('dirichlet','neumann','robin'):
            name=f'boundaries/{j}/{typ}/'
            if name+'indices' not in h:
                continue
            raw=column(h,name+'indices',i)
            idx=raw.astype('i8')
            g=column(h,name+'g',i)
            if (not np.array_equal(raw,idx) or len(idx)!=len(g) or (idx<0).any() or
                    (idx>=n).any() or seen[idx,j].any() or len(np.unique(idx))!=len(idx)):
                raise ValueError('invalid or multiply specified component boundary indices')
            seen[idx,j]=True
            bc[idx,j,0]=(column(h,name+'alpha',i) if typ=='robin' else int(typ=='dirichlet'))
            bc[idx,j,1]=int(typ!='dirichlet')
            bc[idx,j,2]=g
    ids=np.flatnonzero(seen.any(1))
    return ids,bc[ids].reshape(len(ids),3*c)


def quadrature(xy,bd):
    """Approximate lumped quadrature on the released point cloud, not exact FEM mass."""
    interior=np.ones(len(xy),bool)
    interior[bd]=False
    cells=Delaunay(xy).simplices
    # In particular remove chords through the void in a perforated disk.
    cells=cells[interior[cells].any(1)]
    a,b,c=xy[cells].transpose(1,0,2)
    area=.5*np.abs((b-a)[:,0]*(c-a)[:,1]-(b-a)[:,1]*(c-a)[:,0])
    w=np.bincount(cells.ravel(),weights=np.repeat(area/3,3),minlength=len(xy))
    ids=np.flatnonzero(interior)
    d=cKDTree(xy[bd]).query(xy[ids])[0]
    deep=ids[d>=np.quantile(d,.75)]
    return ids,deep,w


def olbc(key,raw,emit):
    import h5py
    n,nb,c=LAYOUT[key]
    geometry=None
    # Fixed geometries: each case is a distinct random boundary problem.
    order=sorted(range(8448),key=lambda i:hashlib.sha256(f'v1-{key}-{i}'.encode()).digest())
    val=set(order[:844])
    for part,count in [('train',8448),('test',256)]:
        with h5py.File(raw/OLBC[key]/(part+'.nc'),'r') as h:
            if len(h['interior/solution'])!=count:
                raise ValueError('unexpected number of OLBC objects')
            for i in range(count):
                group=f'{key}-{part}-{i:05d}'
                split=('val' if part=='train' and i in val else part)
                xy=np.column_stack([column(h,'coordinates',i,j) for j in range(2)]).astype('f8')
                if xy.shape!=(n,2) or np.max(np.abs(xy))>1.00001:
                    raise ValueError('OLBC geometry mismatch')
                xy=np.clip((xy+1)*.5,0,1)
                bd,bc=boundary(h,i,n,c)
                # The first official records have 1308 and 1116 explicitly specified
                # positions, fewer than the nominal 1310/1120. Junctions can be
                # omitted. Keep only real BC tokens and remove *all* geometric
                # boundary nodes from the targets using geometry, not solution values.
                if abs(len(bd)-nb)>32:
                    raise ValueError(f'check OLBC boundary coverage: {len(bd)} vs {nb}')
                sdf=column(h,'interior/sdf',i)
                if len(sdf)!=n or not np.isfinite(sdf).all():
                    raise ValueError('invalid OLBC geometric distance field')
                excluded=np.union1d(bd,np.flatnonzero(np.abs(sdf)<1.e-5))
                if abs(len(excluded)-nb)>32:
                    raise ValueError('unexpected OLBC domain boundary')
                geometry_hash=hashlib.sha256(xy.tobytes()+excluded.tobytes()).digest()
                if geometry!=geometry_hash:
                    interior,deep,w=quadrature(xy,excluded)
                    geometry=geometry_hash
                x=np.zeros((len(bd),8),'f4')
                x[:,:2]=xy[bd]
                x[:,2:2+bc.shape[1]]=bc
                ids=interior
                if split!='test':
                    candidates=deep if split=='val' else interior
                    rng=np.random.default_rng(int(hashlib.sha256(group.encode()).hexdigest()[:16],16))
                    ids=rng.choice(candidates,64,replace=False,p=w[candidates]/w[candidates].sum())
                y=np.column_stack([column(h,'interior/solution',i,j)[ids] for j in range(c)])
                emit(split,f'{i:05d}',group=group,x=x,q=xy[ids],y=y,
                     w=w[ids] if split=='test' else np.ones(len(ids)))
                if i%500==0:
                    print(key,part,i,flush=True)
    return dict(geometry=OLBC[key],body_force='unobserved',source_sampling='64 area-proportional',
                test_quadrature='lumped Delaunay approximation ignoring all-boundary triangles',
                channels='alpha, N-or-Robin flag, g for each displacement or scalar component')
