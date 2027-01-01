"""H311. Model incident roundoff sensitivity of element assembly on the released grids."""
from . import geometry299 as g
from .registry import ar,save,table
from .report69 import archive
from pathlib import Path
import numpy as np,sys,torch,time
D=torch.float64
ROOT="mesh311a"
MASS=("cross","cyclic","direct","inverse")
JOBS=tuple((k,typ)for typ in MASS for k in g.PANELS)
FROZEN={"Disk":"fc907f8bfbf953084d900750ab303ac0d10523011300518c5b178fb1c608f076",
        "Elbow":"be2b6d5c9f50cf787c6b247a9f62b591d57d91b8a45f75997112af850b3cc4a4"}


def name(root,k,typ):return root/(k+"_"+typ+".npz")


def assembly(xy,k,typ):
    import scipy.sparse as sp
    _,_,inside,edge,tri=g.mesh(xy,k)
    x=xy[tri].astype(np.float32)
    a,b,c=x.transpose(1,0,2)
    det=lambda r,t:r[:,0]*t[:,1]-r[:,1]*t[:,0]
    zero=det(b-a,c-a)
    if typ=="cross":
        area=det(a,b)+det(b,c)+det(c,a)
    elif typ=="cyclic":
        area=a[:,0]*(b[:,1]-c[:,1])+b[:,0]*(c[:,1]-a[:,1])+c[:,0]*(a[:,1]-b[:,1])
    elif typ=="inverse":
        area=det(b,c)-a[:,0]*(c[:,1]-b[:,1])+a[:,1]*(c[:,0]-b[:,0])
    elif typ=="direct":
        area=zero
    else:raise ValueError(typ)
    area=np.abs(area)/np.float32(2.)
    assert np.abs(2.*area/np.abs(zero)-1.).max()<.005
    e=np.roll(x,1,axis=1)-np.roll(x,2,axis=1)
    K=(e@e.swapaxes(1,2))/(4.*area[:,None,None])
    M=(np.float32(1.)+np.eye(3,dtype=np.float32))*area[:,None,None]/np.float32(12.)
    i=np.broadcast_to(tri[:,:,None],K.shape).flatten()
    j=np.broadcast_to(tri[:,None,:],K.shape).flatten()
    def csr(A):
        mat=sp.coo_matrix((A.flatten(),(i,j)),shape=(len(xy),len(xy))).tocsr().astype(float)
        return .5*(mat+mat.T)
    return csr(K),csr(M),inside,edge,tri


def matrix(x,idx):
    z=x[idx][:,idx].tocoo()
    T=torch.zeros(z.shape,device="cuda",dtype=D)
    T[torch.as_tensor(z.row,device="cuda").long(),torch.as_tensor(z.col,device="cuda").long()]=torch.as_tensor(z.data,device="cuda")
    return T


def basis(xy):
    # The two nested source models are available on both meshes.
    theta=xy[:,:,None]*np.pi*torch.arange(1,25,device=xy.device,dtype=D)
    a,b=theta.sin().unbind(1)
    grid=(a[:,:12,None]*b[:,None,:12]).flatten(1)
    return torch.cat([grid,a*b],1)


def tick():
    torch.cuda.synchronize()
    return time.perf_counter()


@torch.no_grad()
def run(root,home,i):
    k,typ=JOBS[i]
    p=name(root,k,typ)
    if p.with_suffix(".json").exists():
        assert ar.stamp(p)==ar.get(p.with_suffix(".json"))["sha"]
        print("end",i)
        return
    torch.backends.cuda.matmul.allow_tf32=False
    start=tick()
    xy=g.coords(home,k)
    a,b,c=g.select(xy,k)
    rows=np.r_[a,b,c]
    assert ar.sha(rows.astype("<i8").tobytes())==FROZEN[k]
    S,M,inside,edge,tri=assembly(xy,k,typ)
    X=torch.as_tensor(xy,device="cuda",dtype=D)
    U=basis(X)
    n=len(inside)
    ii=torch.as_tensor(inside,device="cuda")
    A=matrix(S,inside)
    ma=matrix(M,inside)
    delta=tick()-start
    print(k,typ,"prepared",n,round(delta,3),flush=True)
    # A q = lambda M q, q^T M q = I. Keep the sampled eigenvectors and
    # source transforms only, never a dense inverse as a permanent object.
    L=torch.linalg.cholesky(ma)
    H=torch.linalg.solve_triangular(L,A,upper=False)
    H=torch.linalg.solve_triangular(L,H.T,upper=False)
    u0=U[ii]
    print(k,typ,"decomposing",round(tick()-start,2),flush=True)
    eig,V=torch.linalg.eigh(H)
    del H
    Q=torch.linalg.solve_triangular(L.T,V,upper=True)
    del L,V
    print(k,typ,"modes",float(eig.min()),float(eig.max()),round(tick()-start,2),flush=True)
    assert eig.min()>0.
    coeff=Q.T@(ma@u0)
    init=Q@coeff
    diff=float((init-u0).abs().max())
    J=Q[:,::max(1,n//128)]
    residual=float((A@J-(ma@J)*eig[::max(1,n//128)]).norm()/(A@J).norm())
    assert diff<1.e-7 and residual<1.e-7
    sample=Q.new_zeros((len(rows),n))
    remap=np.full(len(xy),-1,dtype=int)
    remap[inside]=np.arange(n)
    here=remap[rows]>=0
    sample[here]=Q[remap[rows[here]]]
    # Non-homogeneous initial boundary vector is used at t0 only.
    # Forcing of interior rows due to boundary elimination is a separate basis.
    A0=M[inside][:,edge]
    trace=np.ascontiguousarray(A0@U[edge].cpu().numpy())
    boundary=np.ascontiguousarray(S[inside][:,edge]@U[edge].cpu().numpy())
    force=Q.T@torch.as_tensor(boundary,device="cuda")
    edgevec=Q.T@torch.as_tensor(trace,device="cuda")
    elapsed=tick()-start
    arrays=dict(rate=eig,projection=sample,coeff=coeff,initial=U[rows],edge=edgevec,xy=X[rows],force=force)
    sha=save(p,**{a:t.cpu().numpy()for a,t in arrays.items()})
    ar.put(p.with_suffix(".json"),dict(panel=k,typ=typ,count=n,minimum=float(eig.min()),maximum=float(eig.max()),
           seconds=elapsed,complete=tick()-start,design=FROZEN[k],sha=sha,reconstruction=diff,residual=residual,
           peak=torch.cuda.max_memory_allocated()))
    print("end",i,flush=True)


def seal(root,home):
    records=[]
    for k,m in JOBS:
        p=name(root,k,m)
        t=ar.get(p.with_suffix(".json"))
        assert ar.stamp(p)==t["sha"]and t["design"]==FROZEN[k]
        records.append(t)
    table(root/"compute.csv",records)
    ar.put(root/"sealed.json",dict(files={name(root,k,m).name:t["sha"]for(k,m),t in zip(JOBS,records)},
        cost=ar.stamp(root/"compute.csv"),design=FROZEN))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["compute.csv","sealed.json"],"pack311_")


if __name__=="__main__":
    root,home,i=sys.argv[1:]
    assert root==ROOT
    if i=="summary":seal(Path(root),Path(home))
    else:run(Path(root),Path(home),int(i))
