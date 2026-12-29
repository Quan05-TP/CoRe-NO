"""Confirm the registered H60 point estimates and quantify post hoc leads.

All interval comparisons here are exploratory. No change to the H60 test.
"""
from pathlib import Path
import sys,csv
import numpy as np
from .verify60 import KEY
from .registry import ar,TICKS,PANELS,STEMS,CHOICES,READERS,NAMES,SLOTS,COSTS,SUMMARY,ACTIONS,table


def run(home,src,dest):
    meta=ar.get(home/SUMMARY/"manifest.json")["sha256"]
    file=home/SUMMARY/"ranks.csv"
    assert ar.stamp(file)==meta["ranks.csv"]
    with file.open()as f:
        rows={(x["tick"],x["panel"],x["view"],x["method"]):[float(x[c])for c in COSTS]
               for x in csv.DictReader(f) if x["gap"]==("8"if x["panel"]=="Maxwell"else "14")}
    q={}
    paths=[]
    for i in SLOTS:
        info=ar.get(src/f"v{i}.json")
        assert info["seal"]==KEY
        if i==0:sel=info["selected"]
        assert sel==info["selected"]
        paths.append(ar.stamp(src/f"v{i}.json"))
        for r in info["stats"]:
            assert r['slot']==i
            q[r['tick'],r['panel'],i]=ar.load(src/f"v_{r['tick']}_{r['panel']}_{i}.npz",r["sha"])
    coeff=[]
    audit=[]
    rng=np.random.default_rng(606731)
    weight=np.vstack((np.ones(8),rng.multinomial(8,np.full(8,1/8),size=10000)))/8.
    samples={n:np.vstack((np.ones(n),rng.multinomial(n,np.full(n,1/n),size=10000))) for n in (128,16)}
    def match(t,p,v,labels,values):
        expected=np.array([rows[t,p,v,k]for k in labels])
        np.testing.assert_allclose(values,expected,rtol=1.e-9,atol=1.e-11)
        audit.append(dict(tick=t,panel=p,view=v,n=expected.size,
                          largest_absolute_error=np.abs(values-expected).max()))
    def check(t,p,grid,choice):
        match(t,p,"paid",READERS,grid[:,0])
        for name in NAMES:match(t,p,name,READERS,grid[:,CHOICES.index(name)])
        match(t,p,"decision",ACTIONS,choice)
        if p!="Maxwell":
            names=[a+"+"+b for a in READERS for b in CHOICES]
            match(t,p,"joint",names,grid.reshape(-1,2))
    def compare(t,p,draw):
        for a,b in [(1,0),(1,2),(3,0),(1,3),(1,4),(1,6),(1,7),(1,8),(1,9),(1,10),(1,11),(2,0)]:
            raw=draw[:,a]/draw[:,b]
            z=100*(1-raw[:,0])
            l,u=np.quantile(z[1:],[.025,.975])
            row=dict(tick=t,panel=p,candidate="+".join(sel[a]),control="+".join(sel[b]),
                risk=draw[0,a,0],base=draw[0,b,0],gain=z[0],low=l,high=u,
                full_ratio=raw[0,1],full_upper=np.quantile(raw[1:,1],.975))
            coeff.append(row)
            if p=="Macro":
                print(t,row["candidate"],row["control"],*np.round([z[0],l,u,row['full_upper']],5))
    for tick in TICKS:
        macro=[]
        for panel in PANELS:
            v=[q[tick,panel,i]for i in SLOTS]
            grid=np.mean([r["grid"]for r in v],0)
            actions=np.mean([r["choice"]for r in v],0)
            check(tick,panel,grid,actions)
            den=v[0]["den"]
            assert all(np.array_equal(den,r["den"])for r in v)
            counts=samples[len(den)]
            num=np.stack([r["terms"]for r in v])
            per=counts@num.reshape(8,len(den),-1)
            d=np.einsum('bs,sbf->bf',weight,per).reshape(len(counts),len(sel),2)/(counts@den)[:,None]
            for i,(a,b) in enumerate(sel):
                np.testing.assert_allclose(grid[READERS.index(a),CHOICES.index(b)],d[0,i])
            compare(tick,panel,d)
            if panel in STEMS:macro.append((grid,actions,d))
        g,a,d=[np.mean(r,0) for r in zip(*macro)]
        check(tick,"Macro",g,a)
        compare(tick,"Macro",d)
    table(dest/"independent.csv",audit)
    table(dest/"exploratory.csv",coeff)
    summary=dict(seal=KEY,scores=sum(q["n"]for q in audit),seed_manifests=paths,ranking=meta["ranks.csv"],
        discrepancy=max(q["largest_absolute_error"]for q in audit))
    print("verified",summary["scores"],summary["discrepancy"])
    ar.put(dest/"summary.json",summary)
    import zipfile,io
    blob=io.BytesIO()
    published=("independent.csv","exploratory.csv","summary.json")
    ar.put(dest/"manifest.json",dict(sha256={f:ar.stamp(dest/f)for f in published}))
    with zipfile.ZipFile(blob,"w")as z:
        for f in published+("manifest.json",):
            z.writestr(zipfile.ZipInfo(f),(dest/f).read_bytes(),compress_type=zipfile.ZIP_DEFLATED)
    h=ar.sha(blob.getvalue())
    ar.write(home/f"point60_{h[:12]}.zip",blob.getvalue())
    print("point",h,flush=True)


if __name__=="__main__":run(*map(Path,sys.argv[1:4]))
