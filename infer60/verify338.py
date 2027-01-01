"""H338. Derive observables and labels afresh; re-score with Helmert coordinates."""
import sys,torch,numpy as np,h5py
from scipy.linalg import helmert
from pathlib import Path
from . import boot336 as b,geometry299 as g
from .registry import ar,table
from .report69 import archive
s=b.s
STAGE="verify338a"

def extract(home,panel):
    xy=g.coords(home,panel)
    hist,ext,dst=g.select(xy,panel)
    root=home/"observe301a"
    m=ar.get(root/"inventory.json")[panel]
    obs=ar.load(root/"exterior"/(panel+".npz"),m["exterior"])
    assert not np.intersect1d(dst,np.r_[hist,ext]).size
    data=[]
    p=home/g.p.STAGE/g.p.TASK[panel][0]
    assert ar.stamp(p)==m["input"]["sha"]
    with h5py.File(p,"r")as fd:
        for start in range(0,s.N,50):
            sl=slice(start,start+50)
            z=fd["u"][sl,:15,:,0].astype(np.float64)
            assert np.array_equal(z[:,0][:,hist[:36]],obs["h"][sl,:36])
            assert np.array_equal(z[:,1:11][:,:,hist],obs["h"][sl,36:].reshape(-1,10,388))
            y=[]
            for j,age in enumerate([13,14]):
                q=obs["q"][sl,j]
                assert np.array_equal(z[:,age][:,ext],q[:,42:])
                assert np.array_equal(z[:,age-1][:,ext],q[:,9:42])
                assert np.array_equal(z[:,age-2][:,ext[:9]],q[:,:9])
                y.append(z[:,age][:,dst]-z[:,age-1][:,dst])
            data.append(np.stack(y,1))
    return s.gpu(np.concatenate(data))


@torch.no_grad()
def run(root,home,i):
    torch.backends.cuda.matmul.allow_tf32=False
    prev=b.source(home)
    block=ar.load(home/s.STAGE/f"{i}.npz",prev["files"][str(i)])
    S,records,names,doc=s.verify(home)
    T=s.gpu(helmert(16,full=True)).T
    torch.testing.assert_close(T.T@T,torch.eye(16,device=T.device,dtype=T.dtype))
    def norm(X):
        z=X@T
        return torch.stack([z[...,1:].norm(dim=-1),z.norm(dim=-1),z[...,0].abs()],-1)
    rows=[]
    for k,panel in enumerate(s.PANELS):
        Y=s.truth(home,k)
        if i==k:
            raw=extract(home,panel)
            assert torch.equal(raw,Y)
            Y=raw
        P=s.capture(home,k,i,S,doc)
        assert block["index"].tolist()==[r["index"]for r in records if r["bank"]==i]
        ref=norm(Y).sum(1)
        den=ref[:,[0,1,1]]
        num=norm(P-Y[:,:,None]).sum(1)
        A=s.gpu(block["num"][k]);B=s.gpu(block["den"][k])
        torch.testing.assert_close(A,num,rtol=5.e-11,atol=5.e-15)
        torch.testing.assert_close(B,den,rtol=5.e-11,atol=5.e-15)
        ratio=((A.sum(0)/B.sum(0))-(num.sum(0)/den.sum(0))).abs()
        rel=(ratio/(1.+num.sum(0)/den.sum(0))).max()
        assert rel<1.e-12
        rows.append(dict(bank=i,panel=panel,raw_rebuilt=int(i==k),n=len(Y),columns=P.size(2),
                         max_abs=float(ratio.max()),max_scaled=float(rel),
                         num_max=float((A-num).abs().max()),den_max=float((den-B).abs().max())))
    ar.put(root/f"{i}.json",dict(rows=rows,source=b.LOCK))
    print("end",i,flush=True)


def seal(root,home):
    rows=[]
    for i in range(8):
        c=ar.get(root/f"{i}.json")
        assert c["source"]==b.LOCK
        rows+=c["rows"]
    assert sum(r["raw_rebuilt"]for r in rows)==2 and sum(r["columns"]for r in rows)==2*2877
    table(root/"check.csv",rows)
    print("rebuild 2/2, maximum scaled difference",max(r["max_scaled"]for r in rows))
    ar.put(root/"sealed.json",dict(source=b.LOCK,sha=ar.stamp(root/"check.csv")))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["check.csv","sealed.json"],"pack338_")


if __name__=="__main__":
    name,path,i=sys.argv[1:]
    assert name==STAGE
    if i=="summary":seal(Path(name),Path(path))
    else:run(Path(name),Path(path),int(i))
