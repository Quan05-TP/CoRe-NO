"""Comparison with non-minimax transfer rules. No predictions leave GPFS."""
from pathlib import Path
import csv,sys,numpy as np
from . import data122 as d
from .registry import table,ar
from .report69 import archive
from .wrap123 import load


def run(home,root):
    files=[]
    def add(name,rows):
        table(root/(name+".csv"),rows)
        files.append(name+".csv")
    out=[]
    for tag,folder,arm_count in ((128,"calibrate128a",18),(129,"calibrate129b",17)):
        rows=load(home/folder,"eval")
        assert len(rows)==12*12*4*2*arm_count
        assert len(set(tuple(row[k]for k in ("panel","gap","arm","step","model"))for row in rows))==len(rows)
        assert set(row["reader"]for row in rows)=={"H53"}
        add("scores%d"%tag,rows)
        add("stats%d"%tag,load(home/folder,"stat"))
        index={}
        for v in rows:
            key=tuple(v[k]for k in ("gap","model","step","arm"))
            index.setdefault(key,{})[v["panel"]]=float(v["error"])
        for (g,m,k,b),scores in sorted(index.items()):
            assert set(scores)==set(d.ALL)
            avg=lambda names:np.mean([scores[n]for n in names])
            out.append(dict(version=tag,gap=g,model=m,step=k,arm=b,macro=avg(d.ALL),
                        public=avg(d.REAL+d.CHALLENGE),simulation=avg(d.SIM),extra=avg(d.CHALLENGE)))
    add("macro",out)
    tests=load(home/"check129a","tests")
    assert len(tests)==48
    add("tests",tests)
    proof=ar.get(home/"check129a"/"solver.json")
    add("solver",[proof])
    archive(home,root,files,"pack129_")


if __name__=="__main__":
    dest,path=sys.argv[1:]
    run(Path(path),Path(dest))
