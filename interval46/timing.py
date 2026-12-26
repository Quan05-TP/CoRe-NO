"""Retrospective H44 diagnostics, segregated from confirmatory training.

Use identical sensors, time step, response and episodes, only change
the latency of the exterior window. Oracle fits use the test outcome.
They bound a direction and must never be treated as a candidate.
"""
from pathlib import Path
import numpy as np
from alias44 import isobel as I,porous as U,curate
from design43 import records as R,report as T

CORE=[(i,j)for i in range(8,12)for j in range(8,12)]
SIDES=[(i,j)for i in range(8,12)for j in (4,15)]


def frames(root):
    # Original seven snapshots, all sixteen internal and eight
    # exterior coordinates needed for a repeated stencil diagnostic.
    pts=CORE+SIDES
    path=root/"isobel"
    proof=R.read(path/"manifest.json")
    assert R.pin(proof)==curate.PINS["isobel"]
    rooms=[]
    for i in range(4):
        for s in (1,2):
            vals=[]
            for p in pts:
                k=I.key((i,s,*p))
                f=path/(k+".npy")
                assert R.checksum(f)==proof["pieces"][k]["file"]
                vals.append(np.load(f,allow_pickle=False))
            v=np.array(vals)
            for b,(_,gaps)in enumerate(I.TAPS):
                for stride in gaps:
                    a=I.CUT[:,None]+np.arange(-4,3)*stride
                    rooms.append(v[:,b,a].transpose(1,2,0))
    yield "isobel",np.concatenate(rooms)
    path=root/"porous"
    proof=R.read(path/"manifest.json")
    assert R.pin(proof)==curate.PINS["porous"]
    x,y=np.array(pts).T
    thermal=[]
    for i in range(2):
        for run in U.RUNS:
            shots=[]
            for j in range(1,11):
                k=U.code((run,i,j))
                f=path/(k+".npy")
                assert R.checksum(f)==proof["pieces"][k]["file"]
                shots.append(np.load(f,allow_pickle=False)[:,x,y])
            d=np.array(shots)
            for j in range(4):thermal.append(d[j:j+7].transpose(1,0,2))
    yield "porous",np.concatenate(thermal)


def address_test(root):
    frames_a=[]
    meta=[]
    for tag,a in frames(root):
        assert a.shape==(6144,7,24)and np.isfinite(a).all()
        truth=np.load(root/tag/"sealed.npy",allow_pickle=False)
        assert np.array_equal((a[:,6,:16]-a[:,5,:16]).astype("f"),truth)
        report=np.load(root/tag/"report.npy",allow_pickle=False)
        # Every original frame at these eight exterior sites except the
        # first is represented among the 75 original scalars.
        ext=a[:,1:5,16:]
        q,_,_=I.geometry()
        d={tuple(t):j for j,t in enumerate(q[:75])}
        order=[d[x,y,t]for t in range(-3,1)for x,y in SIDES]
        assert np.array_equal(ext.reshape(len(a),32).astype("f"),report[:,order])
        frames_a.append(a)
        meta.append(curate.metadata(tag)[1])
    return np.concatenate(frames_a).astype(float),np.concatenate(meta)


def rms(a):return np.sqrt(np.mean(a*a,-1))


def empirical(x,y):
    t=(x*y).sum(-1)
    scale=np.maximum(1.e-125,(x*x).sum(-1))
    size=rms(y)
    base=size.mean()
    f=rms(x-y)
    beta=t/scale
    oracle=rms(x*beta.clip(0.)[:,None]-y)
    assert np.all(oracle<=np.minimum(f,size)+1.e-10*(1.+size))
    # This common multiplier uses the answers and minimizes MSE.
    u=t.sum()/scale.sum()
    corr=t.sum()/np.sqrt(scale.sum()*np.square(y).sum())
    return dict(n=len(y),level=base,power=rms(x).mean()/base,risk=f.mean()/base,
                cosine=corr,align=np.mean(t>0),win=np.mean(f<size),
                oracle=oracle.mean()/base,scale=u,
                ideal=rms(x*u-y).mean()/base)


def panels(m):
    for j,k in enumerate(("Sound","Center","Boundary")):
        mask=m[:,0]==j
        yield k,"all",mask
        if j==0:
            for b in (320,860):
                for l,name in enumerate(("early","late")):
                    yield k,f"{b}_{name}",mask&(m[:,3]==b*2+l)
        else:
            for w in U.WIDTHS:yield k,str(w),mask&(m[:,3]==w)


def interpolate(z):
    weight=np.arange(4,8)/11.
    v=z.reshape(-1,4,2)
    return (v[:,:,:1]*(1.-weight)+v[:,:,1:]*weight).reshape(-1,16)


def stats(root):
    data,m=address_test(root)
    a=np.diff(data[:,:,:16],axis=1)
    b=np.diff(data[:,:,16:],axis=1)
    tests={
        # The latest two exterior increments are both within the
        # original 75. All other entries concern changed information.
        "visibleToVisible":(b[:,2],b[:,3]),
        "visibleLead2":(b[:,3],b[:,5]),
        "hiddenLead2":(a[:,3],a[:,5]),
        "pastToHidden":(interpolate(b[:,3]),a[:,5]),
        "oneToHidden":(interpolate(b[:,4]),a[:,5]),
        "nowToHidden":(interpolate(b[:,5]),a[:,5]),
    }
    out=[]
    for key,label,mask in panels(m):
        for tag,(x,y)in tests.items():
            out.append(dict(panel=key,stratum=label,experiment=tag,**empirical(x[mask],y[mask])))
    return out


if __name__=="__main__":
    import sys
    out=stats(Path(sys.argv[1]))
    R.put(Path(__file__).with_suffix(".csv"),T.serialize(out))
    for r in out:
        if r["stratum"]=="all":
            print(r["panel"],r["experiment"],*[round(r[k],4)for k in
                  ("risk","cosine","align","oracle","scale","ideal")])
