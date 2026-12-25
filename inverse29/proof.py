"""Check every H29 risk, seed comparison and decision off cluster."""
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


def verify_views(folder,risk,b):
    table=index(folder,"view","clock panel measure rival")
    pools=S.groups()
    for k,contrasts in S.CONTRASTS.items():
        columns=[risk[k+s] for s in S.STRATA[k]]
        for rival in (*S.PAIRWISE,"matched","current"):
            for name,weights in contrasts:
                v=table[b,k,name,rival]
                ids=pools[rival] if rival in pools else [A.ARMS.index(rival)]
                a=100.*sum((x[:,ids].min(1)-x[:,0])*w for x,w in zip(columns,weights))
                equal(v["difference"],a[0])
                equal(v["lower"],a[1:].min())
                equal(v["upper"],a[1:].max())
                assert float(v["lo"])<=float(v["hi"])
                # Use the same reductions even for numerical ties.
                exact=np.asarray(weights)@np.stack([(x[:,ids].min(1)-x[:,0])*100. for x in columns])
                if np.min(abs(exact[1:]))>1.e-11:
                    equal(v["positive"],np.sum(exact[1:]>0.))


def check_ablations(folder,risk,b):
    verify_views(folder,risk,b)
    extra=index(folder,"ablate","clock panel rival")
    for k in A.PANELS:
        for reader in S.FOCUS:
            for suf in ("network","raw"):
                arm="Inverse."+reader+"."+suf
                i=A.ARMS.index(A.PRIMARY+"."+suf)
                j=A.ARMS.index(arm)
                paired(extra[b,k,arm],risk[k][:,i],risk[k][:,j])


def diagnostics(folder,stats,raw):
    routes=index(folder,"routes","clock panel")
    oracle=index(folder,"oracle","clock panel candidate")
    diagnostic=index(folder,"diagnostic","clock panel probe")
    frontier=index(folder,"frontier","clock panel estimator quartile")
    group=index(folder,"groups","clock panel unit")
    sens=index(folder,"unitsensitivity","clock panel omit group")
    for b in A.P.CLOCKS:
        for k in A.GROUPS:
            q=routes[b,k]
            primary=stats[b,"native",k,S.NAME]
            ref=float(primary["hold"])
            loss=float(primary["rmse"])
            equal(q["raw"],loss/ref)
            equal(q["event"],raw[b,k,A.PRIMARY]["event"])
            equal(q["value"],raw[b,k,A.PRIMARY]["probability"])
            assert float(q["oracle"])<=min(1.,loss/ref)+1.e-10
            assert float(q["ever"])>=float(q["event"])-1.e-10
            rows=[oracle[b,k,name] for name in S.CANDIDATES]
            equal(sum(float(a["selected"])for a in rows),1.)
            equal(rows[0]["risk"],1.)
            equal(rows[1]["risk"],float(stats[b,"native",k,A.PRIMARY+".network"]["rmse"])/ref)
            equal(rows[-1]["risk"],loss/ref)
            equal(rows[-1]["strict"],q["event"])
            for i,n in (("freeMotion","LockSpeed"),("motion","NoBridge"),("temporal","NoDrift"),
                        ("wave","NoPacket"),("reverse","ReversePath"),("trust","NoShift"),
                        ("flanks","NoFlank"),("prior","Static"),("angle","NoValue")):
                r=stats[b,"native",k,"Inverse."+n+".raw"]
                equal(diagnostic[b,k,i]["gain"],100.*(float(r["rmse"])-loss)/ref)
            for label,a,c in (("packet",9,6),("columns",10,8)):
                equal(diagnostic[b,k,label]["gain"],100.*(float(rows[a]["risk"])-float(rows[c]["risk"])))
            if k not in A.PANELS:continue
            _,uid=S.units(k)
            parts=[group[b,k,str(j)]for j in np.unique(uid)]
            count=np.array([int(n["n"])for n in parts])
            assert np.array_equal(count,np.bincount(uid))
            for name,expected in (("hold",ref),("rmse",loss),("success",q["event"]),("prob",q["value"])):
                equal(np.average([float(r[name])for r in parts],weights=count),expected)
            for name in ("chance","shade","inside","support","flank","agree","peak","lag","dt"):
                z=[frontier[b,k,name,str(i+1)] for i in range(4)]
                num=[int(v["count"]) for v in z]
                assert sum(num)==len(uid)
                for t,w in (("event",q["event"]),("hold",ref),("rmse",loss)):
                    equal(w,np.average([float(a[t])for a in z],weights=num))
                assert np.min(np.diff([float(v["mean"]) for v in z]))>=-1.e-12
            if k not in ("Roll","DevitoIn"):continue
            for j,r in enumerate(parts):
                n=len(uid)-int(r["n"])
                pred=(len(uid)*loss-int(r["n"])*float(r["rmse"]))
                base=(len(uid)*ref-int(r["n"])*float(r["hold"]))
                for c in ("matched","current","all"):
                    result=sens[b,k,str(j),c]
                    assert int(result["remaining"])==n and A.ARMS.index(result["rival"])in S.groups()[c]
                    equal(result["risk"],pred/base)
                    equal(result["gain"],100.*(float(result["opponent"])-pred/base))


def verify(folder,doc):
    stats=index(folder,"risk","clock encoding panel rival")
    cm=index(folder,"comparisons","clock encoding panel rival")
    seed=index(folder,"seeds","clock encoding panel rival")
    env=index(folder,"envelopes","clock encoding panel group rule")
    decisions=index(folder,"decision","clock encoding panel group rule")
    assert len(stats)==53544 and len(cm)==len(seed)==60528 and len(env)==1566
    assert len(decisions)==216 and set(seed)==set(cm)
    assert all(env[k]==v for k,v in decisions.items())
    assert doc["counts"]==dict(risk=53544,comparisons=60528,seeds=60528,
        envelopes=1566,decision=216,units=35696,paths=46,modes=17664,regions=1150,
        calibration=230,retained=1380,mechanism=276,alternative=184,raw_confidence=7866,
        adjusted_confidence=7866,alignment=2944,strip=21528,routes=46,oracle=598,
        diagnostic=690,groups=2304,frontier=432,unitsensitivity=282,ablate=336,view=306)
    pools=S.groups()
    assert [len(pools[k]) for k in ("current","matched","prior","all")]==[296,76,52,387]
    for b in A.P.CLOCKS:
        for encoding in S.CONVENTIONS:
            risk={}
            for p in S.PANELS:
                r=[seed[b,encoding,p,n] for n in A.ARMS]
                z=np.array([[float(a[t])for a in r] for t in ("risk",*("r"+str(i) for i in range(8)))])
                assert z.shape==(9,388) and np.isfinite(z).all()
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
            if encoding=="native":
                check_ablations(folder,risk,b)
    for category in ("matched","prior","current","all"):
        rows=[int(d["stable"])for d in decisions.values()if d["encoding"]=="native"
              and d["group"]==category and d["panel"] not in ("inference","recurring")]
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
    diagnostics(folder,stats,raw)
    print("all comparisons verified",len(cm),len(env),len(decisions),doc["sweep"])


if __name__=="__main__":
    file,sha,dest,code,pin,digest=sys.argv[1:]
    where=Path(dest)/"report"
    manifest=archive(Path(file),sha,where,code,pin,digest)
    verify(where,manifest)
    H.receipt(where.parent/"return.json",dict(archive=Path(file).name,sha=sha))
