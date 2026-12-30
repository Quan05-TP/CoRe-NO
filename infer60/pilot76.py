"""H74/H75 development. No access to the test files in the H76 inventory."""
from pathlib import Path
import sys,torch
from . import bridge76 as alg,score74,score75,source74 as train
from reach53.budget import configure,clock

KEYS=("be96c6086a6974293e863992439f41f5c11f1df5d786f390334d1ce84e291f68","a4c7b0e120afa2ea9bb090a81518db54d2a42cd7298e2146ff31c7566435e236")


@torch.no_grad()
def run(home,i):
    configure()
    g=(14,4)[i//4]
    k=i%4
    source=(score74,score75)[k//2]
    name=source.db.NAMES["field"][k%2]
    book=source.card(home,"field",KEYS[k//2])[0]
    def load(r):return torch.as_tensor(source.db.data(home,"field",book,name,1,g,r),device="cuda")
    h,x,v,y=map(load,("history","pilot","extra","answer"))
    hist=alg.summarize(g,h)
    a=alg.actions(g,hist,x)[0]
    z=torch.stack([alg.features(g,hist,j,torch.cat((x,v[:,:,j]),-1))[0]for j in range(3)],2)
    ctr,rms=alg.ctr,alg.rms
    print("shape",name,g,h.shape,z.shape,a.shape,flush=True)
    den=rms(ctr(y)).sum()
    full=rms(y).sum()
    def line(q,base):
        return [round(float(w),5)for w in (q.sum((0,1))/base)]
    for j in range(8):
        if j<5:act=a[...,j].argmin(-1)
        else:act=torch.full_like(a[:,:,0,0],j-5,dtype=torch.long)
        rows=torch.arange(len(x),device="cuda")[:,None]
        vals=z[rows,torch.arange(x.size(1),device="cuda"),act]
        err=vals-y[...,None,:]
        print("trial",name,g,j,torch.bincount(act.flatten(),minlength=3).tolist(),
             line(rms(ctr(err)),den),line(rms(err),full),flush=True)
    # Test full source mini-batch for finite risk and cost.
    h,q,y=train.fetch(home,i,"field",g,k)
    start=clock("cuda")
    for h0,q0 in zip(h.split(256),q.split(256)):
        hist=alg.summarize(g,h0)
        a=alg.actions(g,hist,q0[:,0:1,:27])[0]
        assert all(t.isfinite().all()for t in (*hist[0],hist[1],a))
    print("speed",len(h),clock("cuda")-start,torch.cuda.max_memory_allocated(),flush=True)
    print("end",i,flush=True)


if __name__=="__main__":
    job,i,path=sys.argv[1:]
    run(Path(path),int(i))
