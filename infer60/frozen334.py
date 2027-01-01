"""H334. Freeze protocol, indexed outputs and identities before opening the vault."""
from pathlib import Path
import numpy as np,torch,csv,sys
from . import ledger329 as l,subspace330 as r,gate333 as g
from .registry import ar,table,save
from .report69 import archive
STAGE="frozen334a"
SOURCES={l.STAGE:"f23ec5071b1fc5a100b2086984a15c9c8caad84b39599402a987e33b8517164d",r.STAGE:"c8e663910eacf63af9c58836e15da8b8578738c0f6a782e7bbc2c96cf250a07c",g.STAGE:"0ed55f52d41c9ba2661f6ab52eaf7fe5827c0208d5f1c4435fbff16ecedf421d"}
INPUT="26bb3c7cbf1f87c2ce231134b4ce28f492acdc295db87dd577ab70f8274a3b04"
PRIMARY="333_Spatial_inner_Pullback"
REFERENCE="330_Target_inner_Profile"
COV="330_Target_inner_Unit"
ZERO="0_Null_Zero"
SCORES=("shape","raw","level")
PANELS=l.PANEL
SPLITS=("all","last240")
REPEATS=10000
SEED=170271
N=l.N
D=torch.double
BOOT=("Blind","Matched","Common","Upstream","Direct","Kernel","Neural","Linear","Reference","Zero")
def methods(home):
    S={}
    for folder,key in SOURCES.items():
        p=home/folder/"sealed.json"
        assert ar.stamp(p)==key
        S[folder]=ar.get(p)
    assert S[l.STAGE]["input"]==INPUT
    assert S[r.STAGE]["source"]==SOURCES[l.STAGE]
    path=home/l.STAGE/"methods.csv"
    assert ar.stamp(path)==S[l.STAGE]["methods"]
    with path.open()as f:records=list(csv.DictReader(f))
    for j,row in enumerate(records):
        for field in ("id","index","local","bank","disk","elbow"):row[field]=int(row[field])
        assert row["index"]==j
    assert len(records)==2589
    assert S[r.STAGE]["modes"]==list(r.MODES)
    assert S[r.STAGE]["versions"]==list(r.t.HYPOS)
    for v,version in enumerate(r.t.HYPOS):
        for j,name in enumerate(r.MODES):
            ref=f"{version}_{name}"
            records.append(dict(index=len(records),bank=4+v,local=j,group="Target",id=330,info="Blind",
                          name=f"330_Target_{ref}",ref=ref,disk=0,elbow=0))
    assert S[g.STAGE]["modes"]==list(g.MODES) and S[g.STAGE]["prior"]==SOURCES[r.STAGE]
    for v,version in enumerate(r.t.HYPOS):
        for j,name in enumerate(g.MODES):
            ref=f"{version}_{name}"
            records.append(dict(index=len(records),bank=4+v,local=len(r.MODES)+j,group="Spatial",id=333,
                              info="Blind",name=f"333_Spatial_{ref}",ref=ref,disk=0,elbow=0))
    records.sort(key=lambda row:(row["bank"],row["local"]))
    for i,row in enumerate(records):row["index"]=i
    names=[row["name"]for row in records]
    assert len(names)==len(set(names))==2877 and PRIMARY in names
    assert sum(r["info"]=="Blind"for r in records)==2185
    return S,records,names


def pools(records):
    out={k:[]for k in BOOT}
    for row in records:
        j=row["index"]
        tag=row["name"]
        if tag==PRIMARY or row["info"]!="Blind":continue
        out["Blind"].append(j)
        if row["id"]in (330,333) and row["ref"].startswith("inner_"):out["Matched"].append(j)
        if row["id"]in (323,324,326,330,333):out["Common"].append(j)
        if row["id"]<330:out["Upstream"].append(j)
        if row["id"]in (309,319):out["Direct"].append(j)
        if row["id"]==309:out["Kernel"].append(j)
        if row["id"]==319:out["Neural"].append(j)
        if tag==COV:out["Linear"].append(j)
        if tag==REFERENCE:out["Reference"].append(j)
        if tag==ZERO:out["Zero"].append(j)
    assert len(out["Blind"])==2184 and len(out["Matched"])==71 and all(out.values())
    return out


def pred(home,S,bank,k):
    z=bank<4
    folder=l.STAGE if z else r.STAGE
    i=2*(bank%4)+k
    src=S[folder]["files"][str(i)]
    f=home/folder/f"{i}.npz"
    blob=ar.load(f,src)
    if z:return blob["y"],[src]
    key=S[g.STAGE]["files"][str(i)]
    ex=ar.load(home/g.STAGE/f"{i}.npz",key)
    assert np.allclose(ex["pred"][:,:,0],blob["pred"][:,:,6],rtol=1.e-12,atol=1.e-14)
    return np.concatenate([blob["pred"],ex["pred"]],2),[src,key]


def run(root,home,i):
    S,records,names=methods(home)
    assert ar.stamp(home/"observe301a"/"inventory.json")==INPUT
    hits=[]
    for k in range(2):
        data,key=pred(home,S,i,k)
        cols=[r for r in records if r["bank"]==i]
        assert [r["local"]for r in cols]==list(range(len(cols)))
        assert data.shape==(N,2,len(cols),16)and np.isfinite(data).all()
        # Independent name and order checks on mirrored readouts.
        if i>=4:
            base,_=pred(home,S,3,k)
            old=[r["name"]for r in records if r["bank"]==3]
            for tag in ("Base","Rounded","Hindcast","Sine"):
                j=old.index("326_Shield_"+r.t.HYPOS[i-4]+"_"+tag)
                assert np.max(np.abs(data[:,:,r.MODES.index(tag)]-base[:,:,j]))<1.e-11
        hits.append(dict(panel=PANELS[k],sha='|'.join(key),columns=len(cols),index=i))
    ar.put(root/f"{i}.json",dict(items=hits,main=PRIMARY,source=SOURCES))
    print(i,hits[0]["columns"])
    print("end",i,flush=True)


def seal(root,home):
    S,records,names=methods(home)
    banks=[]
    for i in range(8):
        d=ar.get(root/f"{i}.json")
        assert d["source"]==SOURCES and d["main"]==PRIMARY
        banks+=d["items"]
    groups=pools(records)
    table(root/"methods.csv",records)
    table(root/"banks.csv",banks)
    ar.put(root/"sealed.json",dict(banks=banks,primary=PRIMARY,sources=SOURCES,input=INPUT,methods=ar.stamp(root/"methods.csv"),
        groups=groups,metrics=SCORES,splits=SPLITS,repeats=REPEATS,seed=SEED))
    print(PRIMARY,[(k,len(v))for k,v in groups.items()])
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["methods.csv","banks.csv","sealed.json"],"pack334_")


if __name__=="__main__":
    name,path,i=sys.argv[1:]
    assert name==STAGE
    if i=="summary":seal(Path(name),Path(path))
    else:run(Path(name),Path(path),int(i))
