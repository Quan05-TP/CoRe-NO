"""Join the two locked prediction stores to the references after release.

Only four compact Trace records and one strip reference need to move
to the NumPy scoring host. The historical inverse stays on its original
host. Verify every file on consumption, including the diagnostic replay.
"""
from pathlib import Path
import hashlib,io,json,sys,zipfile
import numpy as np
from . import seal,geometry as g
R,H,I,E=g.R,g.H,g.I,g.E


def traces():
    return {m+"_"+k+".npz":f"analytic{g.TOTAL}/{m}_{k}.npz"
            for m in R.LAYOUTS for k in ("Trace","TraceJ0")}


def check_public(z,pin):
    assert str(z["pin"])==pin and set(z.files)=={"pin","y","groups","porous"}
    a,b,c=z["y"],z["groups"],z["porous"]
    assert a.shape==(g.LOOK,160)and a.dtype==np.float32
    assert b.shape==(g.LOOK,)and c.shape==(92,2)
    assert all(np.isfinite(x).all()for x in (a,b,c))
    n=[len(np.unique(b[s]))for s in R.CUT.values()]
    assert n[:5]==[480,480,92,1,23]and max(n[5:])<=100
    assert (np.bincount(b[R.CUT["Collision"]])==3).all()
    return a.astype(np.float64),b,c


def package(root,stop,pin,out):
    seal.check(pin,R.locked(stop,pin))
    previous=R.locked(R.SRC/"local.json",R.LOCAL)
    public=root/"scoring"/"public.npz"
    with np.load(public,allow_pickle=False)as z:
        check_public(z,pin)
    source={"public.npz":public}
    for name,k in traces().items():
        assert H.checksum(root/k)==previous["files"][k]
        source[name]=root/k
    if not out.exists():
        with zipfile.ZipFile(out,"x",8,compresslevel=6)as z:
            for name,f in source.items():
                z.write(f,name)
    with zipfile.ZipFile(out)as z:
        assert z.namelist()==list(source)
        assert all(z.read(k)==v.read_bytes()for k,v in source.items())
    print("targets",out.name,out.stat().st_size,H.checksum(out),H.checksum(public),flush=True)


def read_test(home,doc,pin,archive,expected):
    assert H.checksum(archive)==expected
    with zipfile.ZipFile(archive)as z:
        assert z.namelist()==["public.npz",*traces()]
        raw=z.read("public.npz")
    with np.load(io.BytesIO(raw),allow_pickle=False)as z:
        y,_,_=check_public(z,pin)
    proof=R.locked(home/"deployment25"/"closed.json",doc["closed"])
    t=home/"curator25"/"truth.npy"
    assert H.checksum(t)==proof["reference"]["file"]
    assert H.checksum(home/"curator25"/"sources.json")==proof["source"]
    private=np.load(t,allow_pickle=False)
    assert private.shape==(g.SIM,160)and I.tag(private)==proof["reference"]["array"]
    assert np.isfinite(private).all()
    # y, private are both already in chronological order.
    x=[]
    for mode in R.LAYOUTS:
        a=E.inputs(home/"external25",home/"deployment25",mode,R.CLOSED)
        assert I.tag(a)==doc["observations"][mode]
        x.append(a[g.ORDER])
    # Advanced indexing of the core can yield a column-major matrix.
    # The zero prediction uses row-major order. Keep the exact hold
    # check without depending on the order of floating point reduction.
    v=np.concatenate((R.core(y),R.core(private)))
    compact=np.ascontiguousarray(v)
    assert np.array_equal(v,compact) and compact.dtype==v.dtype
    np.testing.assert_allclose(g.rms(v),g.rms(compact),rtol=4.e-15,atol=0.)
    return np.stack(x),y,compact,hashlib.sha256(raw).hexdigest()


class Scorer:
    def __init__(self,home,pin,archive,expected):
        self.home=home
        self.pin=pin
        self.bundle=archive
        self.checksum=expected
        self.doc=seal.check(pin,R.locked(home/"all_predictions25.json",pin))
        self.records=home/("forecast_"+R.CODE[:10])
        self.x,self.strip,self.y,self.public=read_test(home,self.doc,pin,archive,expected)
        self.mask=g.invert_policy(self.x)
        self.local=R.locked(R.SRC/"local.json",self.doc["local"])
        self.consumed=set()
        assert self.y.shape==(g.TOTAL,16)and self.y.dtype==np.float64

    def npz(self,name):
        path=self.records/name
        raw=path.read_bytes()
        assert hashlib.sha256(raw).hexdigest()==self.doc["files"][name]
        self.consumed.add(name)
        return np.load(io.BytesIO(raw),allow_pickle=False)

    def reference(self,mode,arm):
        name=mode+"_"+arm+".npz"
        if arm=="Hold":
            return np.zeros((g.TOTAL,16),dtype=np.float64),0.
        if arm in R.NUMERIC:
            z=self.npz(name)
        else:
            k=traces()[name]
            with zipfile.ZipFile(self.bundle)as pack:
                data=pack.read(name)
            assert self.local["files"][k]==hashlib.sha256(data).hexdigest()
            z=np.load(io.BytesIO(data),allow_pickle=False)
        with z:
            assert str(z["mode"])==mode and str(z["arm"])==arm
            assert str(z["input"])==self.doc["observations"][mode]
            result=z["output"][g.ORDER].astype(np.float64)
            return result,float(z["seconds"])

    def read(self,mode,arm,seed,budget):
        name=R.key(mode,arm,seed,budget)+".npz"
        with self.npz(name)as z:
            d={k:z[k][g.ORDER].astype(np.float64)for k in ("factor","deep")}
            if arm in g.PROFILES:
                d["strip"]=z["strip"][g.EXTERNAL].astype(np.float64)
                assert np.array_equal(R.core(d["strip"]),d["deep"][:g.LOOK])
            if arm==H.BUS:
                for k in ("action","features","logits"):
                    d[k]=z[k][g.ORDER].astype(np.float64)
                assert np.array_equal(d["factor"],d["features"][:,0])
        if arm==H.BUS:
            # Diagnostic is already in quartet order.
            with self.npz("frozen_"+name)as z:
                d["frozen"]=z["value"].astype(np.float64)
        return d

    def assigned(self,part):
        expected=set()
        if part=="aux":
            expected={k for k in R.extras()if not k.startswith("frozen_")}
        else:
            assert part in R.BUDGETS
            expected={R.key(*q)+".npz"for q in R.tuples()if q[3]==part}
            expected.update(k for k in R.extras()if k.startswith("frozen_")and
                            k.endswith("_"+part+".npz"))
        return expected

    def manifest(self,part,path,outputs):
        expected=self.assigned(part)
        assert self.consumed==expected,(len(self.consumed),len(expected))
        info=dict(artifact=self.pin,part=part,version="h25-summary1",archive=self.checksum,
                  public=self.public,inputs=len(expected),selection=I.tag(self.mask),
                  files={k:H.checksum(path/k)for k in outputs})
        H.receipt(path/"index.json",info)


def launch(root,stop,pin,out):
    from . import public
    public.release(root,stop,pin)
    package(root,stop,pin,out)


if __name__=="__main__":
    launch(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],Path(sys.argv[4]))
