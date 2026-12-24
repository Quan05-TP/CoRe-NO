"""Workstation verification of the compact report and all matched decisions.

Only compare against a pinned forecast, target packet and analysis.
No figures are used for choosing a model or changing a deployment.
"""
from pathlib import Path
import sys,io,csv,json,zipfile,hashlib,math,itertools
import numpy as np
from . import report as R
P,H,A,T,G=R.P,R.H,R.A,R.T,R.G


def read(folder,name):
    with (folder/(name+".csv")).open(newline="",encoding="utf8") as h:
        yield from csv.DictReader(h)


def index(folder,name,tags):
    t=tags.split()
    m={}
    for r in read(folder,name):
        k=tuple(r[s]for s in t)
        assert k not in m,(name,k)
        m[k]=r
    return m


def equal(x,y):
    a,b=float(x),float(y)
    if math.isnan(a) and math.isnan(b):
        return
    assert math.isclose(a,b,abs_tol=2.e-9,rel_tol=2.e-10),(a,b)


def archive(file,sha,dest,code,pin,digest,draws=R.DRAWS):
    assert H.checksum(file)==sha
    with zipfile.ZipFile(file)as z:
        assert sorted(z.namelist())==sorted([*R.FILES,"manifest.json"])
        assert z.testzip() is None
        raw=z.read("manifest.json")
        doc=json.loads(raw)
        assert {k:doc[k] for k in ("pin","code","draws","packet")}==dict(
               pin=pin,code=code,packet=digest,draws=draws)
        assert set(doc["counts"])==set(R.LOG) and set(doc["files"])==set(R.FILES)
        assert set(doc["scores"])==set(P.CLOCKS) and all(len(v)==64 for v in doc["scores"].values())
        for f in R.FILES:
            data=z.read(f)
            assert hashlib.sha256(data).hexdigest()==doc["files"][f]
            assert data.count(b"\n")==doc["counts"][f[:-4]]+1
        dest.mkdir(parents=True,exist_ok=True)
        for f in [*R.FILES,"manifest.json"]:
            if not (dest/f).is_file():
                with (dest/f).open("xb")as stream:
                    stream.write(z.read(f))
            assert z.read(f)==(dest/f).read_bytes()
    return doc


def paired(row,a,b):
    # a,b contain the point and the eight normalized seed risks.
    diff=(b-a)*100.
    for k,n in (("primaryRisk",a[0]),("opponentRisk",b[0]),("gain",diff[0]),
                ("wins",sum(diff[1:]>0)),("least",min(diff[1:])),
                ("reduction",100.*(1.-a[0]/b[0]) if b[0]>0. else np.nan)):
        equal(row[k],n)
    assert float(row["lo"])<=float(row["hi"])
    assert int(row["stable"])==int(all(diff[1:]>0.) and float(row["lo"])>0.)


def verify_groups(folder):
    keys="clock policy test panel "
    rep=index(folder,"replicates",keys+"rival")
    cm=index(folder,"comparisons",keys+"rival")
    pub=index(folder,"public","clock policy panel reader")
    con=index(folder,"controlled","clock policy panel contrast reader")
    env=index(folder,"envelopes",keys+"group rule")
    decisions=index(folder,"decisions","clock policy endpoint group")
    gate=index(folder,"gate","clock policy group")
    assert len(rep)==len(cm)==6*4*(len(R.ALL)+len(R.EXTERNAL))
    assert rep.keys()==cm.keys()
    seen=set()
    check=set()
    for b,mode in itertools.product(P.CLOCKS,R.R.POLICIES):
        passes={}
        for test in R.TOTALS:
            if test=="fields":
                names,panels,wt=R.EXTERNAL,R.X.PANEL,R.WT
            else:
                names,panels,wt=R.ALL,R.FAMILIES,[1./3.]*3
            pools=R.groups(names)
            trial={}
            for panel in [*panels,"macro"]:
                base=(b,mode,test,panel)
                a=[]
                for name in names:
                    key=(*base,name)
                    r=rep[key]
                    v=np.asarray([r["risk"],*[r["r"+str(i)] for i in range(8)]],float)
                    assert np.isfinite(v).all()and v.min()>=0.
                    a.append(v)
                    equal(r["skill"],100.*(1.-v[0]))
                    if panel!="macro":
                        leaf=(pub[b,mode,panel,name]if test=="fields"else
                              con[b,mode,panel,"first",name])
                        div="rmse"if test=="fields"else "error"
                        equal(leaf["skill"],r["skill"])
                        equal(float(leaf[div])/float(leaf["hold"]),v[0])
                    if name=="Hold":
                        np.testing.assert_array_equal(v,np.ones(9))
                z=trial[panel]=np.stack(a,1)
                for j,name in enumerate(names):
                    paired(cm[(*base,name)],z[:,0],z[:,j])
                if panel=="macro":
                    composite=sum(w*trial[k]for w,k in zip(wt,panels))
                    np.testing.assert_allclose(z,composite,atol=3.e-12,rtol=1.e-12)
                for group,ids in pools.items():
                    key=(*base,group,"one")
                    seen.add(key)
                    pair=env[key]
                    assert names.index(pair["rival"])in ids
                    best=z[:,ids].min(1)
                    equal(pair["opponentRisk"],z[0,names.index(pair["rival"])])
                    paired(pair,z[:,0],best)
                    if panel=="macro":
                        key=(*base,group,"perPanel")
                        seen.add(key)
                        row=env[key]
                        against=sum(w*trial[k][:,ids].min(1)for w,k in zip(wt,panels))
                        paired(row,z[:,0],against)
                        assert (against<=best+1.e-11).all()
                        alt=row["rival"].split(" | ")
                        assert len(alt)==3 and all(names.index(n)in ids for n in alt)
                        for p,op in zip(panels,alt):
                            equal(trial[p][0,names.index(op)],trial[p][0,ids].min())
                        d=decisions[b,mode,test,group]
                        check.add((b,mode,test,group))
                        count=sum(int(env[b,mode,test,p,group,"one"]["stable"]) for p in panels)
                        yes=int(count==3 and int(row["stable"])==1)
                        passes.setdefault(group,[]).append(yes)
                        assert int(d["stablePanels"])==count and int(d["passAll"])==yes
                        for k in ["macro","lo","hi","wins"]:
                            equal(d[k],row["gain"if k=="macro"else k])
        for group,bits in passes.items():
            r=gate[b,mode,group]
            assert (len(bits),sum(bits),int(bits==[1,1]))==tuple(
                int(r[k]) for k in ("endpoints","passed","both"))
    assert seen==env.keys() and check==decisions.keys()
    print("matched pairs",len(rep),"envelopes",len(seen),"full decisions",len(check),flush=True)

def verify_breakdowns(folder):
    pub=index(folder,"public","clock policy panel reader")
    con=index(folder,"controlled","clock policy panel contrast reader")
    groups=list(R.thermal_slices())
    masks={(a,b):u for a,b,u in groups}
    temp={}
    for r in read(folder,"thermal"):
        h=(r["clock"],r["policy"],r["reader"])
        group=r["rule"],r["condition"]
        u=masks[group]
        n=int(r["n"])
        assert u.sum()==n>0
        err,base=[float(r[k])for k in ("rmse","hold")]
        equal(G.points(err,base),r["skill"])
        rows=temp.setdefault(h,{})
        assert group not in rows
        rows[group]=np.array([err*n,base*n,n])
    assert len(temp)==6*len(R.EXTERNAL)
    for (b,p,reader),d in temp.items():
        a=pub[b,p,"Square",reader]
        ref=np.array([float(a["rmse"]),float(a["hold"]),1.])*176
        data=np.array([d["group",key] for key in R.Y.CONDITIONS])
        np.testing.assert_allclose(data.sum(0),ref,rtol=2.e-11)
        np.testing.assert_allclose(sum(v for (rule,t),v in d.items()if rule=="time"),ref)
        for k,values in d.items():
            if k[0]=="time":
                continue
            use=masks[k].reshape(22,8)
            assert np.all(use==use[:,:1])
            np.testing.assert_allclose(data[use[:,0]].sum(0),values,rtol=2.e-11)
    print("square group/time/omission checks",sum(map(len,temp.values())),flush=True)
    del temp
    total={}
    for r in read(folder,"stratified"):
        h=tuple(r[k]for k in ("clock","policy","panel","contrast","reader"))
        k=(r["mesh"],r["age"])
        a=np.array([r["error"],r["hold"]],float)
        equal(r["skill"],G.points(*a))
        g=total.setdefault(h,{})
        assert k not in g
        g[k]=a
    assert total.keys()==con.keys()
    for h,g in total.items():
        record=con[h]
        equal(G.points(*g["all","all"]),record["skill"])
        np.testing.assert_allclose(g["all","all"],np.array([record["error"],record["hold"]],float)*R.Q.NFILE*R.N,
                                   rtol=3.e-12,atol=1.e-19)
        for age in set(v for k,v in g):
            a=[v for (key,a),v in g.items() if key!="all"and age==a]
            assert len(a)==4
            np.testing.assert_allclose(np.sum(a,0),g["all",age],rtol=3.e-12,atol=1.e-19)
        if h[2]=="plume":
            for m in set(k for k,v in g):
                a=[v for (key,a),v in g.items() if key==m and a!="all"]
                assert len(a)==2
                np.testing.assert_allclose(np.sum(a,0),g[m,"all"],rtol=3.e-12,atol=1.e-19)
    print("strata closure",sum(map(len,total.values())),flush=True)


def verify_law(folder):
    pub=index(folder,"public","clock policy panel reader")
    action=index(folder,"actions","clock policy test panel")
    pace=index(folder,"pace","clock panel route")
    groups=index(folder,"transport","clock panel zone model")
    metrics=("whitened","cost","innovation","square","movement","rotated","across")
    for b,panel in itertools.product(P.CLOCKS,R.X.PANEL):
        entries=[pace[b,panel,k]for k in ("near","blend","native")]
        a=pace[b,panel,"all"]
        assert sum(int(t["count"])for t in entries)==int(a["count"])
        for tag in ("hold","native","predicted","mix","modelScale","fullScale"):
            equal(a[tag],sum(float(t[tag])*float(t["share"]) for t in entries if int(t["count"])))
        main=pub[b,"pilot",panel,P.CHOICE]
        equal(a["predicted"],main["rmse"])
        equal(a["hold"],main["hold"])
        equal(a["gain"],action[b,"pilot","fields",panel]["gain"])
        for model in T.E.LAW:
            u={d:groups[b,panel,d,model]for d in T.E.DOMAINS}
            for k in metrics:
                v={d:float(row[k])for d,row in u.items()}
                equal(v["complete"],.6*v["outer"]+.4*v["deep"])
                equal(v["deep"],.5*v["deepReal"]+.5*v["deepComplex"])
                equal(v["deep"],.25*v["deepMean"]+.75*v["deepFine"])
            for k,row in u.items():
                ref=groups[b,panel,k,"full"]
                equal(float(row["cost"])-float(ref["cost"]),row["gain"])
                equal(.5*(float(row["whitened"])-float(ref["whitened"])),row["gain"])
                if model=="diagonal":
                    equal(row["square"],row["innovation"])
    prob=index(folder,"probability","clock policy panel action region probe")
    gauss=index(folder,"gaussian","clock panel region covariance")
    for r in read(folder,"uncertainty"):
        b,panel,region,variant=[r[k]for k in ("clock","panel","region","vs")]
        if variant in T.B.MODELS:
            alt=prob[b,"pilot",panel,"raw",region,variant]
        else:
            alt=gauss[b,panel,region,variant]
        score=gauss[b,panel,region,"full"]
        equal(score["success"],alt["success"])
        equal(r["improvement"],float(alt["brier"])-float(score["brier"]))
    for r in read(folder,"value"):
        b,panel,region,variant=[r[k]for k in ("clock","panel","region","vs")]
        equal(prob[b,"pilot",panel,"raw",region,variant]["brier"],r["other"])
        equal(gauss[b,panel,region,"combined"]["brier"],r["combined"])
        equal(r["gain"],float(r["other"])-float(r["combined"]))
    print("verified ordered transport and probability scores",len(groups),len(gauss),flush=True)

def verify_paths(folder):
    data=index(folder,"paths","clock policy reader panel depth band")
    for k,v in data.items():
        equal(v["error"],float(v["dc_error"])+float(v["ny_error"])+.125*float(v["q_error"]))
        equal(v["error"],float(v["pred"])+float(v["truth"])-2.*float(v["cross"]))
        if k[-1]=="all":
            for name in ("truth","pred","error","cross","last_truth","last_error","q_pred",
                         "q_error","q_truth","q_real","last_pred","dc_error","ny_error"):
                equal(v[name],sum(float(data[(*k[:-1],band)][name]) for band in ("mean","residual")))
    def metric(b,panel,arm,band):
        rows=[data[b,"pilot",arm,panel,d,band]for d in ("4","5")]
        get=lambda field:sum(float(v[field])for v in rows)
        return dict(last=1.-G.ratio(get("last_error"),get("last_truth")),
             all=1.-G.ratio(get("error"),get("truth")),
             quadrature=1.-G.ratio(get("q_error"),get("q_truth")),
             phase=G.ratio(get("path_real"),get("path_mass")),
             alignment=G.ratio(get("q_real"),np.sqrt(get("q_truth")*get("q_pred"))))
    for row in read(folder,"physics"):
        b,panel,a,k,band=[row[j]for j in ("clock","panel","vs","metric","band")]
        own=metric(b,panel,P.NOMINEE,band)[k]
        other=metric(b,panel,a,band)[k]
        equal(row["main"],own)
        equal(row["compared"],other)
        equal(row["gain"],own-other)
    print("Parseval and deep path tests",len(data),flush=True)


def check(folder):
    verify_groups(folder)
    verify_breakdowns(folder)
    verify_law(folder)
    verify_paths(folder)


def accept(file,sha,result,code,pin,digest):
    doc=R.Y.R.locked(result/"commitment"/A.RECORD,pin)
    A.check(doc,code,R.Y.LOCAL)
    dest=result/"final"
    ledger=archive(file,sha,dest,code,pin,digest)
    check(dest)
    H.receipt(dest/"receipt.json",dict(archive=file.name,sha=sha,
            manifest=H.checksum(dest/"manifest.json"),rows=sum(ledger["counts"].values())))


if __name__=="__main__":
    accept(Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3]),*sys.argv[4:7])
