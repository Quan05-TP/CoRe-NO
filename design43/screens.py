"""Local screening recipes and a lossless table of printed development scores."""
import ast,csv,re
from pathlib import Path

SEEDS=(43537,43541,43543)
TRIALS={
    "clockA43":["OrderDense","Cone","March","Regress","Conv","DeepONet","Fourier","Attention"],
    "clockP43":["Prolong","OrderDense","Cone"],
    "clockLong43":["OrderDense","Cone","OrderHybrid","Window"],
    "swapA43":[0,1,2,3,4,9,10,14,18,19],
    "swapB43":[],
}


def run(base,which):
    from . import clock as C,arrangement as D,prolong
    choices=TRIALS[which]
    for seed in (SEEDS if which=="swapB43"else SEEDS[:1]):
        print(seed,flush=True)
        if which.startswith("swap"):
            pairs=[(j,False)for j in choices]
            if which=="swapB43":
                pairs=([(9,False),(9,True),(4,False),(4,True),(0,False)]if seed==SEEDS[0]
                       else [(0,False),(9,False),(9,True)])
            readers=[lambda t,j=j,o=o:D.Specialist(t,j,off=o) for j,o in pairs]
        else:readers=[prolong.Prolong if m=="Prolong"else m for m in choices]
        n,t,r=(16384,67.,.00054)if which=="clockLong43"else (5120,24.,.00065)
        C.development(base,readers,steps=n,limit=t,lr=r,seed=seed)


def parse(log,which):
    seed=SEEDS[0]
    meta=None
    for line in log.splitlines():
        if line.isdecimal():
            seed=int(line)
            assert seed in SEEDS
        if " {'time':"in line:
            owner,content=line.split(" ",1)
            value,draw,params=content.rsplit(" ",2)
            meta=ast.literal_eval(value)
            continue
        if meta is None:continue
        if line in ("time","fixed"):
            arm=line
            continue
        match=re.fullmatch(r"(\w+) \[([.\d ]+)\](?: \d+)?",line)
        if not match:continue
        name,numbers=match.groups()
        entries=numbers.split()
        assert len(entries)==8
        steps,seconds=meta[arm]
        yield [which,seed,owner,name,arm,steps,round(seconds,3),draw,int(params),*entries]


def table(folder,target):
    rows=[]
    for which in TRIALS:
        log=(folder/(which+".log")).read_text("utf8")
        out=list(parse(log,which))
        assert len({(r[1],r[2])for r in out})==(11 if which=="swapB43" else len(TRIALS[which]))
        for key in {(r[1],r[2]) for r in out}:
            assert {r[4]for r in out if tuple(r[1:3])==key}=={"fixed","time"}
        rows.extend(out)
    with target.open("w",encoding="utf8",newline="")as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow("run seed reader output budget updates elapsed draw_digest12 params heat waves Ra8e5 Ra1p4e5 Ra1p3e4 paths2 paths6 paths14".split())
        w.writerows(rows)
    return rows
