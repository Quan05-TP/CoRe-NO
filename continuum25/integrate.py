"""Consume checked reduction archives, independently recheck order and losses."""
from pathlib import Path
import hashlib,shutil,sys,json,zipfile
import numpy as np
from . import geometry as g,seal,custody
R,H,I,E=g.R,g.H,g.I,g.E
FILES={"aux":("decision.npy","analytical.csv","replay.npy","replay.csv","ambiguity.csv","rank.csv"),
       "paired":("spectra.npy","paths.csv","recovery.csv","bins.csv","retained.csv",
                 "support.csv","brier.npy","brier_sign.npy","transfer.csv","actions.npy")}
BASE=("external.npy","signed.npy","stratified.npy")
WORK="verified25"


def install(root,pin,source,sha,part,packet):
    assert part in (*R.BUDGETS,"aux")
    assert H.checksum(source)==sha
    folder=root/WORK/pin/part
    folder.mkdir(exist_ok=True,parents=True)
    with zipfile.ZipFile(source,allowZip64=True)as z:
        expected=set(BASE)|set(FILES["aux"if part=="aux"else"paired"])
        keys=z.namelist()
        assert set(keys)==expected|{"index.json"}and len(keys)==len(expected)+1
        raw=z.read("index.json")
        d=json.loads(raw)
        assert d["artifact"]==pin and d["part"]==part and d["version"]=="h25-summary1"
        assert d["public"]==H.checksum(root/"scoring"/"public.npz")and d["archive"]==packet
        assert set(d["files"])==expected
        assert d["inputs"]==(22 if part=="aux"else 720)
        for name,check in d["files"].items():
            p=folder/name
            if not p.exists():
                temp=p.with_suffix(".part")
                with temp.open("wb")as t,z.open(name)as f:
                    shutil.copyfileobj(f,t,1024*512)
                assert H.checksum(temp)==check
                temp.replace(p)
            assert H.checksum(p)==check
        H.receipt(folder/"index.json",d)
    H.receipt(folder/"package.json",dict(file=source.name,checksum=sha,index=H.checksum(folder/"index.json")))
    print("installed",part,pin,sha,len(keys),flush=True)


def array(folder,name):
    a=np.load(folder/(name+".npy"),mmap_mode="r",allow_pickle=False)
    assert a.dtype.kind in "biuf"and np.isfinite(a).all()
    return a


def validate(folder,part,pin):
    pkg=json.loads((folder/"package.json").read_bytes())
    d=R.locked(folder/"index.json",pkg["index"])
    assert d["artifact"]==pin and d["part"]==part and d["version"]=="h25-summary1"
    assert set(d["files"])==set(BASE)|set(FILES["aux"if part=="aux"else"paired"])
    for k,v in d["files"].items():
        assert H.checksum(folder/k)==v
    return d


def selected(root,doc):
    fields=[]
    for m in R.LAYOUTS:
        x=E.inputs(root,root/"deployment25",m,R.CLOSED)
        assert I.tag(x)==doc["observations"][m]
        fields.append(x[:,:16])
    assert np.array_equal(*fields)
    return H.choice(fields[0][g.ORDER])


def legacy(root,y,mask,local):
    work=np.empty((3,g.NS,g.LOOK,43))
    times=[]
    for i in range(g.NS):
        pair=[]
        for mode in R.LAYOUTS:
            u=[]
            for name in ("main","scatter"):
                path=f"historical/{name}/{mode}/round{i}.npz"
                assert H.checksum(root/path)==local["files"][path]
                with np.load(root/path,allow_pickle=False)as z:
                    assert list(z["names"])==local["controls"]
                    assert int(z["index"])==i and str(z["mode"])==mode
                    u.append(z["prediction"])
                    times.append(dict(index=i,mode=mode,group=name,cases=len(u[-1]),
                             setup=float(z["setup"]),inversions=float(z["inversions"]),
                             apply=float(z["apply"]),shared=str(z["inverse"])))
            p=np.concatenate(u)[g.EXTERNAL]
            assert p.shape==(g.LOOK,43,16)
            pair.append(np.sqrt(np.mean((p-y[:,None])**2,axis=2)))
        for k in range(3):
            work[k,i]=g.by_policy(mask[:g.LOOK],k,*pair)
    return work,times


def verify_local(root,folder,doc,mask,y):
    local=R.locked(R.SRC/"local.json",doc["local"])
    ref=array(folder,"external")
    np.testing.assert_allclose(ref[:,0,:,0],np.broadcast_to(g.rms(y),(3,len(y))),
                               rtol=2.e-13,atol=1.e-19)
    # First measure from independently loaded forecasts and chronological
    # outcomes on the local host. Confirm every Trace and TraceJ0 column.
    for key in ("Trace","TraceJ0"):
        pair=[]
        for m in R.LAYOUTS:
            name=f"analytic{g.TOTAL}/{m}_{key}.npz"
            assert H.checksum(root/name)==local["files"][name]
            with np.load(root/name,allow_pickle=False)as z:
                assert str(z["input"])==doc["observations"][m]
                pair.append(z["output"][g.EXTERNAL])
        for k in range(3):
            p=g.by_policy(mask[:g.LOOK],k,*pair)
            np.testing.assert_allclose(g.rms(p-y),ref[k,0,:,R.REF.index(key)],
                                       rtol=1.e-12,atol=1.e-17)
    for k in BASE[1:]:
        q=array(folder,k[:-4])
        assert np.array_equal(q[0,...,0],q[1,...,0])and np.array_equal(q[0,...,0],q[2,...,0])
    return legacy(root,y,mask,local)


class Study:
    def __init__(self,root,stop,pin,report,parts=R.BUDGETS):
        doc=seal.check(pin,R.locked(stop,pin))
        self.root=root/WORK/pin
        self.report=report
        self.pin=pin
        self.mask=selected(root,doc)
        public=root/"scoring"/"public.npz"
        with np.load(public,allow_pickle=False)as z:
            y,self.units,porous=custody.check_public(z,pin)
        self.porous=grid(root,porous)
        stamps=[]
        for k in ("aux",*parts):
            folder=self.root/k
            record=validate(folder,k,pin)
            assert record["public"]==H.checksum(public)
            assert record["selection"]==I.tag(self.mask)
            stamps.append(record["archive"])
            for name in ("index.json","package.json",*(f for f in record["files"]if f.endswith(".csv"))):
                src=folder/name
                # AUX is a reserved DOS device. Keep archive part names
                # intact and give the public report a portable path.
                out=report/("analytical" if k=="aux" else k)/name
                out.parent.mkdir(parents=True,exist_ok=True)
                if not out.exists():
                    shutil.copyfile(src,out)
                assert H.checksum(src)==H.checksum(out)
        assert len(set(stamps))==1
        assert np.array_equal(array(self.root/"aux","decision"),self.mask)
        self.history,times=verify_local(root,self.root/"aux",doc,self.mask,R.core(y))
        g.table(report/"legacy_cost.csv",times)
        H.receipt(report/"sources.json",dict(predictions=pin,targets=stamps[0],
             local=doc["local"],public=H.checksum(public),closed=doc["closed"]))
        decision(report,self.mask)
        print("verified reductions",parts,pin,flush=True)

    def joint(self,part,k,key):
        assert part in R.BUDGETS and k in range(3)
        a,b=(array(self.root/d,key)[k]for d in (part,"aux"))
        assert a.shape[0]==g.NS and b.shape[0]==1 and a.shape[1:-1]==b.shape[1:-1]
        assert a.shape[-1]==len(R.READERS)and b.shape[-1]==len(R.REF)
        terms=[a,np.broadcast_to(b,(*a.shape[:-1],b.shape[-1]))]
        if key=="external":
            terms.append(self.history[k])
        v=np.concatenate(terms,axis=-1)
        assert v.shape[-1]==len(R.prescribed(key=="external"))and v.min()>=0.
        return v


def grid(root,porous):
    # Match each condition to the already audited header, in reserve
    # order. Keep cases with common (Ra,L) but different material.
    from . import public
    items,_,_=public.manifests(root)
    cols=[]
    for key,j,sha,_,_ in items:
        if key=="Porous":
            f=root/"sealed"/key/"proof"/(str(j)+".json")
            h=R.locked(f,sha)
            a,b=porous[len(cols)]
            assert (a,b)==(h["ra"],h["length"])
            cols.append(h["condition"].split("/")[0])
    assert len(cols)==92 and len(set(cols))==4
    return porous,np.array(cols)


def decision(report,mask):
    rows=[]
    for panel,s in g.ALLSL.items():
        a=mask[s]
        mixed=int((a.reshape(-1,4).sum(1)%4!=0).sum())if panel in g.FAMILY else ""
        rows.append(dict(panel=panel,total=len(a),Twelve=int((~a).sum()),
                    Thermal1Now=int(a.sum()),mixedQuartets=mixed))
    g.table(report/"pilot.csv",rows)


if __name__=="__main__":
    install(Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3]),*sys.argv[4:7])
