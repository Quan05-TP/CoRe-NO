"""H341. Read the same physical proposals for simulation-only training or inference."""
import sys,torch,numpy as np
from pathlib import Path
from . import stress339 as u,shift340 as w,frozen334 as f
from .registry import ar,table,save
from .report69 import archive
STAGE="features341a"
SOURCES={u.STAGE:"605c9a540a061a8078ad59a9db587e49cde5732ec2e29a9390ec649718f6f8f0",w.STAGE:"2aebfca8236383bed2c437402ae1542a8daffd1f2502518c6f62f37e48856728"}
MODES=u.MODES
TRAIN=tuple(u.COND)+tuple(w.TRAIN)
TEST=w.HOLD
NAMES=("330_Base","330_Rounded","330_Hindcast","330_Sine","330_Profile","330_Nuisance",
       "330_Unit","330_Adversarial","330_Stable","330_Mixed","330_Smooth","330_Shared",
       "330_Difference","330_Kernel","330_Auto","330_Uniform","330_Choice","330_Law",
       "333_Joint","333_Mean","333_Soft","333_Pullback","333_SelectAverage","333_SelectDeep",
       "323_Frequency","323_Sparse","323_HeatFit","323_WaveFit","323_Derivative","323_LawPrior",
       "323_cg_5e-06","323_cg_1e-07","323_bicg_1e-06","323_Stack","323_Selected","323_Gate")
BASIS=[MODES.index(v)for v in NAMES]
R=NAMES.index("330_Profile")
assert len(BASIS)==len(set(BASIS))==36 and BASIS[R]==6
def C(x):
    return x-x.mean(-1,keepdim=True)
def n(x):
    return x.norm(dim=-1).clamp_min(1.e-22)
def gpu(x):
    return torch.as_tensor(x,device="cuda",dtype=torch.double)
def fetch(home):
    out={}
    for name,key in SOURCES.items():
        path=home/name/"sealed.json"
        assert ar.stamp(path)==key
        d=ar.get(path)
        assert d["modes"]==list(MODES)
        out[name]=d["files"]
    return out

def read(home,spec,i,j):
    train=j<len(TRAIN)
    if j<5:folder,index=u.STAGE,j
    else:folder,index=w.STAGE,j if train else j-len(TRAIN)
    name=f"{i}_{index}.npz"
    data=ar.load(home/folder/name,spec[folder][name])
    assert ("Y"in data)==train
    return tuple(gpu(data[k])for k in ["P","m","clock","X","Q","external"])+((gpu(data["Y"]),)if train else ())

def public(home,k):
    # Explicitly exclude public labels. Upstream H334 stores H323 separately.
    i=k+2
    pr,m,c,X,Q=f.g.load(home,i)
    addon=f.g.decide(pr,m,c,X,Q)[0]
    _,d=f.l.read(home,323,i)
    assert np.array_equal(d["choice"],ar.load(home/f.r.STAGE/f"{i}.npz",
         ar.get(home/f.r.STAGE/"sealed.json")["files"][str(i)])["choice"])
    P=torch.cat([pr,addon,gpu(d["pred"])],2)
    return P,m,c,X,Q,gpu(d["metrics"])

def features(P,m,c,X,Q,W):
    # Each feature uses only its own request. Gains computed on instrument
    # groups use the centered ratio and movement with matching denominators.
    s=P[:,:,BASIS]
    anchor=s[:,:,R]
    d=s-anchor[:,:,None]
    dc=C(d)
    ds=n(dc)
    dm=d.mean(-1)*4.
    b=n(anchor)
    t=n(C(anchor))
    # Blind scales are used only to condition the readout.
    qs=ds.quantile(.65,dim=-1).clamp_min(t*1.e-8)
    qm=dm.abs().quantile(.65,dim=-1).clamp_min(b*1.e-8)
    scale=torch.stack([qs,qm],-1)
    z=dc/ds[...,None]
    gram=z@z.mT
    mag=ds/qs[...,None]
    # Signed mean ratios are represented relative to the primary sign.
    # Preserve global sign equivariance if every proposal changes sign.
    v=dm/qm[...,None]*anchor.mean(-1,True).sign()
    def log(x):return x.clamp(1.e-13,1.e9).log()
    def signed(x):return x.sign()*x.abs().log1p()
    keep=[0,1,2,3,4,6,11,13,15,16,22,24,25,26,29,33,35,37,38,39]
    joints=[0,1,2,5,6,9,10,11,15,20,22,23,24,32,40,48,49,50,60,62,63,66]
    base=X[:,:,:,6:7,0].clamp_min(1.e-15)
    delta=X[:,:,:,keep,6]/base
    y=X[:,:,:,keep,0]/base
    signed_gain=(1.-y.square()+delta.square())/(2.*delta.clamp_min(1.e-9))
    sign=torch.where(delta>1.e-6,signed_gain,0.).clamp(-1.,1.)
    # Delta and ratio use the same unobserved group in each fold.
    raw=X[:,:,:,keep,1]/X[:,:,:,6:7,1].clamp_min(1.e-15)
    cm=X[:,:,:,keep,2]/X[:,:,:,6:7,2].clamp_min(1.e-15)
    stuff=[log(y).clamp(-5,5),log(raw).clamp(-5,5),log(cm).clamp(-5,5),sign,
           log(delta).clamp(-10.,5.),log(base),log(X[:,:,:,6,1]),log(X[:,:,:,6,2]),
           log(W[:,:,joints,:3]),log(W[:,:,joints,9]),
           signed(m[:,:,6,11:]),(Q==c[:,:,1:2]).double(),log(qs/t),log(qm/b),log(t/b),
           log(mag).clamp(-15,12),signed(v),gram[...,::6]]
    x=torch.cat([a.reshape(*b.shape,-1)for a in stuff],2)
    assert x.isfinite().all()and torch.isfinite(scale).all()
    return x,s,scale


@torch.no_grad()
def run(root,home,i):
    torch.backends.cuda.matmul.allow_tf32=False
    spec=fetch(home)
    allrows=[];files={}
    def one(tag,args):
        x,p,s=features(*args[:6])
        flip=features(*[v.flip((0,1))for v in args[:6]])[0]
        torch.testing.assert_close(flip,x.flip((0,1)),rtol=1.e-8,atol=1.e-11)
        verify=features(-args[0],*args[1:6])[0]
        torch.testing.assert_close(verify,x,rtol=1.e-8,atol=1.e-11)
        assert p.shape[2:]==(36,16)and p.size(1)==2
        keep=dict(x=x.float(),p=p,s=s)
        if len(args)==7:keep["y"]=args[6]
        name=tag+".npz"
        files[name]=save(root/name,**{key:q.cpu().numpy()for key,q in keep.items()})
        allrows.append(dict(name=name,n=len(p),dim=x.size(-1),labels=int("y"in keep)))
    for j in range(len(TRAIN)+len(TEST)):one(f"{i}_{j}",read(home,spec,i,j))
    if i<2:one(f"p{i}",public(home,i))
    ar.put(root/f"{i}.json",dict(rows=allrows,files=files,source=SOURCES))
    print("end",i,flush=True)


def seal(root,home):
    files={};rows=[]
    for i in range(8):
        d=ar.get(root/f"{i}.json")
        assert d["source"]==SOURCES
        rows+=d["rows"];files.update(d["files"])
    assert len(files)==len(rows)==122
    for key,sha in files.items():assert ar.stamp(root/key)==sha
    assert len({r["dim"]for r in rows})==1
    print(len(rows),rows[0]["dim"],sum(r["n"]for r in rows if r["labels"]))
    table(root/"records.csv",rows)
    ar.put(root/"sealed.json",dict(files=files,sources=SOURCES,test=TEST,train=TRAIN,basis=NAMES))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["records.csv","sealed.json"],"pack341_")


if __name__=="__main__":
    name,path,i=sys.argv[1:]
    assert name==STAGE
    if i=="summary":seal(Path(name),Path(path))
    else:run(Path(name),Path(path),int(i))
