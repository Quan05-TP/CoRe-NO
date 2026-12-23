"""Exterior-only density histories for PDEArena's conditional buoyancy task."""
from pathlib import Path
import io,sys,json,h5py,numpy as np
from concurrent.futures import ThreadPoolExecutor,as_completed
from ..h15.ranges import request,npfile,read,write,sha
from ..h17.confined import LAGS
from ident import panels,crossfield

REV="777ab1693937a050f4e22c271c4c4797b24952ab"
BASE="https://huggingface.co/datasets/pdearena/NavierStokes-2D-conditoned/resolve/"+REV+"/"
ITEMS=("144507_0.41515","198210_0.28116","239034_0.41192","296623_0.36405",
       "337593_0.21189","391655_0.39347","392220_0.21019","415574_0.34337",
       "431952_0.28230","452445_0.28940","471851_0.25628","541088_0.27776",
       "600990_0.24994","61949_0.39758","646244_0.29433","795328_0.26651",
       "806639_0.23428","891793_0.28931","950847_0.37016")
TOTAL=704729352
FRAME=128*128*8
CUT=32
# Every official test file. First eight histories per buoyancy coefficient.
N=8
def url(item):return BASE+"NavierStokes2D_test_"+item+".h5"
class Header(io.BytesIO):
    def seek(self,n,k=0):
        if k==2:return super().seek(TOTAL+n,0)
        return super().seek(n,k)

def audit(root,item):
    f=root/"smoke"/"index"/(item+".json")
    if f.exists():return
    q=url(item)
    b=request(q,0,65536,TOTAL)[0]
    with h5py.File(Header(b),"r")as g:
        v=g["test/u"]
        t=g["test/t"]
        z=g["test/buo_y"]
        if v.id.get_offset()!=5384 or v.shape!=(32,56,128,128) or v.dtype.str!="<f8"or v.chunks:
            raise ValueError("smoke storage")
        if t.id.get_offset()!=704714504 or z.id.get_offset()!=TOTAL-256:raise ValueError("metadata")
    tail=request(q,704714504,TOTAL-704714504,TOTAL)[0]
    params=np.frombuffer(tail[-256:],"<f8")
    times=np.frombuffer(tail[:32*56*8],"<f8").reshape(32,56)
    if not (params==params[0]).all()or round(float(params[0]),5)!=float(item.split("_")[-1]):
        raise ValueError("forcing")
    if not (np.diff(times)>0).all()or not (times[0]==times).all():raise ValueError("clock")
    write(f,dict(header=sha(b),clock=times[0].tolist(),forcing=float(params[0]),
                 metadata=sha(tail),url=q))

def episode(root,item,j):
    folder=root/"smoke"
    k=item+"_"+str(j)
    x=folder/"cache"/(k+".npz")
    y=folder/"reference"/(k+".npz")
    ledger=folder/"proof"/(k+".json")
    if ledger.exists():return
    parts=[]
    checks=[]
    for t,n in ((0,1),(CUT-24,1),(CUT-16,1),(CUT-8,1),(CUT-4,7)):
        b=request(url(item),5384+FRAME*(j*56+t),n*FRAME,TOTAL)[0]
        checks.append([t,n,sha(b)])
        q=np.frombuffer(b,dtype="<f8").reshape(n,128,128)
        if not np.isfinite(q).all():raise ValueError("nonfinite")
        if t>0:parts.append(crossfield._exterior(q[:CUT+1-t]))
        if n>1:a=panels.coarsen(q[-2:])[:,8:12,8:12].astype("f4")
    npfile(x,x=np.vstack(parts).astype("f4"),lag=LAGS)
    npfile(y,y=(a[1]-a[0]).reshape(16))
    write(ledger,dict(archive=item,episode=j,initial=checks[0][-1],
                     input=sha(x.read_bytes()),response=sha(y.read_bytes()),hashes=checks))

def make(root,workers):
    bad=[]
    with ThreadPoolExecutor(workers)as pool:
        list(pool.map(lambda item:audit(root,item),ITEMS))
        jobs={pool.submit(episode,root,k,j):(k,j)for j in range(N)for k in ITEMS}
        for n,f in enumerate(as_completed(jobs)):
            try:f.result()
            except Exception as e:
                print(jobs[f],str(e)[:110],flush=True)
                bad.append(jobs[f])
            if n%10==9:print(n+1,len(bad),flush=True)
    if bad:raise ValueError("retry")
    print("smoke complete",N*len(ITEMS),flush=True)
if __name__=="__main__":make(Path(sys.argv[1]),int(sys.argv[2]))
