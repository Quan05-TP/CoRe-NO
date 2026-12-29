"""Census. The curator alone uses field names, complete time series and outcome blocks."""
from pathlib import Path
from dataclasses import replace
import itertools
import sys
from . import horizon_data as h
from . import lineage
from . import archive as ar
from .horizon_split import split,identity
from .horizon_thermal import run

PLUMES=(445836,453645,509778,516276,585798,588619,597835,598061,62191,666797,
        766353,772445,788927,792379,796133,857242,857666,875147,901648,946391)
SAMPLES=tuple(itertools.product((39500,64500,93400,137600,183500,202500),(1.115,1.735,2.475,3.28),range(2)))
START=(22437083,1973)
PANELS=("Scatter","Maze","Jump","Plume","Rolls","Elastic")
COUNTS=(99,100,100,160,48,61)
UNITS=(99,100,100,20,24,2)
WINDOWS=(2673,2700,2700,2400,3456,2196)


def inventory():
    scatter,maze=list(h.inventory())[:2]
    def chunk(f,i):
        return replace(f,pos=i,url=f.url.replace("/valid/","/train/").replace(
            "_chunk_"+str(f.pos)+".","_chunk_"+str(i)+"."))
    yield replace(chunk(scatter,8),rows=99,size=8036286464)
    yield chunk(maze,10)
    for k in (8,9):
        jump=chunk(scatter,k)
        url=jump.url.replace("inclusions","discontinuous").replace(
            "c17cd1d16fd351594ccea628e575650b404c4a91","1103c80a2975647674a07e08bcf5be0fe4c71ea1")
        yield replace(jump,panel="Jump",url=url)
    for i,seed in enumerate(PLUMES):
        u=h.BASE+"pdearena/NavierStokes-2D/resolve/cd99556a883a20acb9102c1f4bfdfae66ae33495/"
        yield h.File("Plume",i,u+f"NavierStokes2D_test_{seed}_0.50000.h5","test/u",
                     25,14,5,128,128,5384,137685784,"<f8")
    for i,(k,n,offset,size)in enumerate((("EIT",28,1778384896,14109638656),
                                          ("CAR",33,2097152000,16634609664))):
        u=h.WELL+"viscoelastic_instability/resolve/cf278827760865b35ae89326f919bb85abc49372/data/train/"
        yield h.File("Elastic",i,u+"viscoelastic_instability_"+k+".hdf5","t0_fields/pressure",
                     n,60,-1,512,512,offset,size)


def work(f):
    if f.panel=="Plume":
        for j in range(8):yield 8*f.pos+j,j,f.pos
    elif f.panel=="Jump":
        for j in range(1,100,2):
            i=50*(f.pos-8)+j//2
            yield i,j,i
    elif f.panel=="Elastic":
        for j in range(f.rows):yield 28*f.pos+j,j,f.pos
    else:yield from h.work(f)


def historical(public,private):
    groups,src,initial=lineage.older(public,private)
    # Conservative whole-file exclusions. For H19 use its even rows.
    used=set.union(*groups.values(),set(initial))
    for kind,full,evens in (
            ("maze",[1,2,8,9,12,13,14,15],[6,7]),
            ("inclusions",list(range(9,28)),[]),
            ("discontinuous",list(range(8))+list(range(10,18)),[8,9])):
        prefix="Maze-train-"if kind=="maze"else "Acoustic-train-acoustic_scattering_"+kind+"_"
        for k in full+evens:
            for j in range(0,100,2 if k in evens else 1):
                used.add(prefix+f"chunk_{k}-{j:03d}")
    assert not set(PLUMES)&{126488,142303,153464,234661,350240,403421,429973,433343}
    candidates=[lineage.identity(dict(url=f.url,row=j))for f in inventory()
                if f.panel in lineage.BY_NAME for _,j,_ in work(f)]
    assert len(set(candidates))==len(candidates)==299 and not set(candidates)&used
    return used,initial,src


def extend(horizon,public,private):
    def update(seen,items,blocks,sources):
        used,initial,src=historical(public,private)
        sources["expanded_ids"]=dict(records=len(used),evidence=src,
                                        sha=ar.sha(("\n".join(sorted(used))+"\n").encode()))
        seen.update(initial.values())
        assert ar.stamp(horizon/"manifest.json")==lineage.H54
        for p,m in ar.get(horizon/"manifest.json")["panels"].items():
            f=horizon/(p+"Sources.json")
            assert ar.stamp(f)==m["provenance"]
            rows=ar.get(f)
            assert len(rows)==m["records"]
            for r in rows:
                q=r["info"]
                seen.add(q["initial"])
                blocks.add(q["block"])
                items.add(identity(q,True))
            sources["frontier/"+p]=dict(sha=ar.stamp(f),records=len(rows))
    return update


def partition(root,previous,more,horizon,public,private,pilot,options,answers,audit):
    assert ar.stamp(more/"manifest.json")==lineage.H53
    stamps=[]
    for f in inventory():
        if f.panel!="Elastic":continue
        t=ar.get(root/"headers"/(f.tag+".json"))["clock"]
        intervals=[]
        for i,j,_ in work(f):
            r=ar.get(root/"proof"/f"Elastic{i}.json")
            a=r["info"]["first"]
            intervals.append((t[j][a],t[j][a+6],j))
        q=sorted(intervals)
        assert all(x[1]<y[0]for x,y in zip(q,q[1:]))
        stamps.append(q)
    ar.put(audit/"segments.json",stamps)
    split(root,previous,pilot,options,answers,audit,
          survey=(PANELS,COUNTS,UNITS,WINDOWS,SAMPLES,inventory,work),past=more,start=START,
          audit_extension=extend(horizon,public,private))


if __name__=="__main__":
    mode=sys.argv[1]
    if mode=="retrieve":
        historical(*map(Path,sys.argv[4:6]))
        h.download(Path(sys.argv[2]),int(sys.argv[3]),inventory,work)
    elif mode=="simulate":run(Path(sys.argv[2]),int(sys.argv[3]),Path(sys.argv[4]),SAMPLES,START)
    elif mode=="split":partition(*map(Path,sys.argv[2:]))
    else:raise ValueError(mode)
