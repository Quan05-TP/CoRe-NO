"""Check every H27 risk, seed comparison and decision off cluster."""
from pathlib import Path
import sys
import json
import zipfile
import numpy as np
from response26.proof import equal, paired, index
from . import score as S
A,H,G,E = S.A,S.H,S.G,S.E


def archive(path,sha,dest,code,pin,digest):
    assert H.checksum(path)==sha
    with zipfile.ZipFile(path) as z:
        keys = (*S.FILES,"manifest.json")
        assert sorted(z.namelist())==sorted(keys) and z.testzip() is None
        doc = json.loads(z.read("manifest.json"))
        assert (doc["code"],doc["pin"],doc["packet"],doc["draws"])==(code,pin,digest,10000)
        assert set(doc["counts"])==set(S.TABLES) and set(doc["files"])==set(S.FILES)
        for name in S.FILES:
            b = z.read(name)
            assert E.A.A.ident(b)==doc["files"][name] and b.count(b"\n")==doc["counts"][name[:-4]]+1
        dest.mkdir(parents=True,exist_ok=True)
        for name in keys:
            f = dest/name
            b = z.read(name)
            if not f.exists():
                with f.open("xb") as stream:
                    stream.write(b)
            assert f.read_bytes()==b
    return doc


def verify(folder,doc):
    stats = index(folder,"risk","clock panel rival")
    cm = index(folder,"comparisons","clock panel rival")
    raw = index(folder,"seeds","clock panel rival")
    env = index(folder,"envelopes","clock panel group rule")
    final = index(folder,"decision","clock panel group rule")
    assert len(stats)==1764 and len(cm)==len(raw)==2016 and len(env)==234 and len(final)==24
    assert set(raw)==set(cm)
    assert all(env[k]==v for k,v in final.items())
    pools = E.groups(A.ARMS)
    assert len(pools["current"])==124 and len(pools["matched"])==118
    for b in A.P.CLOCKS:
        risk = {}
        for panel in (*A.GROUPS,E.MACRO):
            r = [raw[b,panel,name] for name in A.ARMS]
            z = np.array([[float(a[t]) for a in r] for t in ("risk",*("r"+str(i) for i in range(8)))])
            assert z.shape==(9,126) and np.isfinite(z).all()
            assert np.all(z[:,S.HOLD]==1.)
            for j,n in enumerate(A.ARMS):
                paired(cm[b,panel,n],z[:,0],z[:,j])
                if panel!=E.MACRO:
                    item = stats[b,panel,n]
                    equal(z[0,j],float(item["rmse"])/float(item["hold"]))
                    equal(100.*(1.-z[0,j]),item["skill"])
                if panel=="Hamburg":
                    sub = [float(stats[b,t,n]["rmse"]) for t in ("Ra1e8","Ra1e9")]
                    equal(np.mean(sub),stats[b,panel,n]["rmse"])
            for kind,ids in pools.items():
                u = env[b,panel,kind,E.SINGLE]
                paired(u,z[:,0],z[:,ids].min(1))
                equal(z[0,A.ARMS.index(u["rival"])],z[0,ids].min())
            if panel==E.MACRO:
                np.testing.assert_allclose(z,np.mean([risk[n] for n in A.PRIMARY],0),atol=1.e-13)
                for kind,ids in pools.items():
                    u = env[b,panel,kind,E.ENVELOPE]
                    rival = sum(.25*risk[n][:,ids].min(1) for n in A.PRIMARY)
                    paired(u,z[:,0],rival)
            risk[panel] = z
    for group in ("matched","current"):
        results = [int(r["stable"]) for r in final.values() if r["group"]==group and r["panel"]!="Maze"]
        assert len(results)==10 and int(all(results))==doc["sweep"][group]
    print("all paired rows checked",len(cm),len(env),doc["sweep"])


if __name__=="__main__":
    file,sha,dest,code,pin,digest = sys.argv[1:]
    where = Path(dest)/"report"
    manifest = archive(Path(file),sha,where,code,pin,digest)
    verify(where,manifest)
    H.receipt(where.parent/"return.json",dict(archive=Path(file).name,sha=sha))
