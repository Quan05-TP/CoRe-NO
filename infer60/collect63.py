"""Independent ancillary tables for the historical and synthetic controls."""
import io,sys,zipfile
from pathlib import Path
from .report import aggregate,read
from .ledger63 import ar,SLOTS,table
from .probe63 import PROBE
from .recovery63 import COUNTS,SIGMA,FREQ,N as TRIALS


def gather(home):
    target=home/"ancillary63a"
    inventory={}
    log={}
    for title,folder,stem,keys in (
        ("challenge",PROBE,"challenge",("tag","gap","clock","method","kind","view","policy")),
        ("history",PROBE,"history",("panel","gap","clock","method","policy")),
        ("recovery","recovery63a","seed",("action","order","frequency","noise","wave"))):
        rows=[]
        for slot in SLOTS:
            path=home/folder/f"{stem}{slot}.csv"
            entry=ar.get(path.with_suffix(".json"))
            log[title+str(slot)]=entry
            assert entry["slot"]==slot
            data=list(read(path,entry["sha"]))
            assert len(data)==entry.get("rows",entry.get("count"))
            if title=="recovery":
                assert len(data)==7*len(COUNTS)*len(SIGMA)*len(FREQ)*4
                assert all(int(u["n"])==TRIALS for u in data if u["wave"]=="all")
            rows.extend(data)
        adjusted=list(aggregate(rows,keys))
        assert len(adjusted)*len(SLOTS)==len(rows)
        assert all(r["entries"]==8 for r in adjusted)
        if title=="challenge":
            assert all(q["risk"]>=1.-1.e-5 and q["sensitivity"]<2.e-5
                       for q in adjusted if q["kind"]=="silent")
        dest=target/(title+".csv")
        table(dest,adjusted)
        inventory[dest.name]=ar.stamp(dest)
        print(title,len(adjusted),flush=True)
        if title=="recovery":
            for r in adjusted:
                if r["action"]=="Diameter" and r["wave"]=="all" and float(r["noise"])==0.:
                    print("orders",r["order"],r["frequency"],*(round(r[k],5)for k in
                         ("clock","identified_missed","Gradient","Continuation","WaveSet","matched")),flush=True)
    for folder,name in (("review63b","cpu"),("review63bgpu","gpu")):
        p=home/folder/"controls.csv"
        assert (p.parent/"test.log").read_text().splitlines()[-1]=="end"
        file=target/(name+".csv")
        ar.write(file,p.read_bytes())
        inventory[file.name]=ar.stamp(file)
    ar.put(target/"seeds.json",log)
    inventory["seeds.json"]=ar.stamp(target/"seeds.json")
    ar.put(target/"manifest.json",dict(sha256=inventory))
    bf=io.BytesIO()
    with zipfile.ZipFile(bf,"w")as z:
        for f in sorted([*inventory,"manifest.json"]):
            z.writestr(zipfile.ZipInfo(f),(target/f).read_bytes(),compress_type=zipfile.ZIP_DEFLATED)
    data=bf.getvalue()
    sha=ar.sha(data)
    p=home/("controls63_"+sha[:12]+".zip")
    ar.write(p,data)
    print("archive",p.name,len(data),sha,flush=True)


if __name__=="__main__":gather(Path(sys.argv[1]))
