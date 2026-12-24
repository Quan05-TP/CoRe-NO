"""Check every H28 risk, seed comparison and decision off cluster."""
from pathlib import Path
import sys,hashlib
import json
import zipfile
import numpy as np
from response26.proof import equal, paired, index
from . import score as S
A,H,G = S.A,S.H,S.G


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
            assert hashlib.sha256(b).hexdigest()==doc["files"][name] and b.count(b"\n")==doc["counts"][name[:-4]]+1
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
    stats=index(folder,"risk","clock encoding panel rival")
    cm=index(folder,"comparisons","clock encoding panel rival")
    seed=index(folder,"seeds","clock encoding panel rival")
    env=index(folder,"envelopes","clock encoding panel group rule")
    decisions=index(folder,"decision","clock encoding panel group rule")
    assert len(stats)==14520 and len(cm)==len(seed)==18480 and len(env)==816
    assert len(decisions)==216 and set(seed)==set(cm)
    assert all(env[k]==v for k,v in decisions.items())
    assert doc["counts"]==dict(risk=14520,comparisons=18480,seeds=18480,
        envelopes=816,decision=216,units=9680,paths=22,modes=3432,regions=550,
        calibration=110,retained=660,mechanism=132,alternative=88,raw_confidence=2354,
        adjusted_confidence=2354,alignment=572,strip=4664)
    pools=S.groups()
    assert [len(pools[k]) for k in ("current","matched","prior","all")]==[138,132,12,219]
    for b in A.P.CLOCKS:
        for encoding in S.CONVENTIONS:
            risk={}
            for p in S.PANELS:
                r=[seed[b,encoding,p,n] for n in A.ARMS]
                z=np.array([[float(a[t])for a in r] for t in ("risk",*("r"+str(i) for i in range(8)))])
                assert z.shape==(9,220) and np.isfinite(z).all()
                assert np.all(z[:,S.HOLD]==1.)
                np.testing.assert_allclose(z[1:].mean(0),z[0],rtol=2.e-10,atol=1.e-14)
                risk[p]=z
                for j,n in enumerate(A.ARMS):
                    paired(cm[b,encoding,p,n],z[:,0],z[:,j])
                    equal(100.*(1.-z[0,j]),r[j]["skill"])
                    if p in A.GROUPS:
                        raw=stats[b,encoding,p,n]
                        u=float(raw["rmse"])/float(raw["hold"])
                        equal(100.*(1.-u),raw["pooledSkill"])
                        if p!="PIV":
                            equal(z[0,j],u)
                if p in S.MACROS:
                    w=S.MACROS[p]
                    np.testing.assert_allclose(z,sum(v*risk[t]for v,t in zip(w,A.PANELS)),
                                               atol=1.e-14,rtol=2.e-12)
                for key,ids in pools.items():
                    v=env[b,encoding,p,key,"single"]
                    low=z[:,ids].min(1)
                    paired(v,z[:,0],low)
                    equal(z[0,A.ARMS.index(v["rival"])],low[0])
                    if p in S.MACROS:
                        u=env[b,encoding,p,key,"perPanel"]
                        t=sum(k*risk[label][:,ids].min(1) for label,k in zip(A.PANELS,S.MACROS[p]))
                        paired(u,z[:,0],t)
                        assert np.all(t<=low+1.e-10)
            np.testing.assert_allclose(risk["PIV"],np.mean([risk[q]for q in S.PIV],0),
                                       rtol=2.e-12,atol=1.e-14)
    for category in ("matched","prior","current","all"):
        rows=[int(d["stable"])for d in decisions.values()if d["encoding"]=="native"
              and d["group"]==category and d["panel"] not in ("six","withoutDEIM")]
        assert len(rows)==14 and int(all(rows))==doc["sweep"][category]
    raw=index(folder,"raw_confidence","clock panel arm")
    scores=index(folder,"calibration","clock panel estimator")
    paths=index(folder,"paths","clock panel")
    regions=index(folder,"regions","clock panel estimator region")
    modes=index(folder,"modes","clock panel arm band")
    units=index(folder,"units","clock encoding panel rival")
    strip=index(folder,"strip","clock panel arm step")
    for b in A.P.CLOCKS:
        for k in A.GROUPS:
            q=paths[b,k]
            equal(sum(float(q[x]) for x in S.TAGS),1.)
            assert all(-1.e-9<=float(q[x])<=1.+1.e-9 for x in S.TAGS)
            for key in ("brier","probability","event"):
                equal(raw[b,k,A.PRIMARY][key],scores[b,k,"chance"][key])
            for h in S.READERS:
                c=scores[b,k,h]
                equal(c["brier"],regions[b,k,h,"central"]["brier"])
                assert all(0.<=float(c[x])<=1. for x in ("brier","probability","event"))
            equal(.25,scores[b,k,"half"]["brier"])
            for n in S.MEANS:
                r=modes[b,k,n,"joint"]
                equal(r["rmse"],stats[b,"native",k,n+".raw"]["rmse"])
                equal(r["skill"],stats[b,"native",k,n+".raw"]["pooledSkill"])
            for j in S.CONVENTIONS[1:]:
                for n in A.ARMS:
                    a=stats[b,"native",k,n]
                    h=stats[b,j,k,n]
                    equal(a["hold"],h["hold"])
                    gap=float(units[b,j,k,n]["disagreement"])
                    assert abs(float(a["rmse"])-float(h["rmse"]))<=gap+1.e-10
                equal(0.,units[b,j,k,"Hold"]["disagreement"])
            for n in A.STRIP:
                for step in ("-1","0","1","2"):
                    h=strip[b,k,n,step]
                    equal(G.points(float(h["rmse"]),float(h["hold"])),h["skill"])
    print("all comparisons verified",len(cm),len(env),len(decisions),doc["sweep"])


if __name__=="__main__":
    file,sha,dest,code,pin,digest=sys.argv[1:]
    where=Path(dest)/"report"
    manifest=archive(Path(file),sha,where,code,pin,digest)
    verify(where,manifest)
    H.receipt(where.parent/"return.json",dict(archive=Path(file).name,sha=sha))
