"""Replay the unmodified held evaluation in the registered tie order.

JSON sorts method keys on disk. Reconstruct the roster before calling
the frozen statistic so argmin on exact ties displays the same label.
"""
from pathlib import Path
import sys,json
from . import repeat_score as a,repeat_freeze as f
from ..h15.ranges import sha
from ..h15.publish import equal


def check(folder,pin):
    raw=(folder/"lock.json").read_bytes()
    if sha(raw)!=pin:raise ValueError("seal")
    d=json.loads(raw)
    if d["programs"]!=f.programs()or d["methods"]!=list(f.roster()):raise ValueError("program")
    r=json.loads((folder/"records.json").read_bytes())
    if r["lock"]!=pin or r["design"]!=a.m.PIN or r["draws"]!=a.REPS:raise ValueError("record")
    for name in f.SYSTEMS:
        panel=r["panels"][name]
        if panel["volume"]!=2560:raise ValueError("draws per condition")
        for key,rules in panel["rules"].items():
            if sum(rules["times"])!=75 or len(set(rules["actions"]))!=75:raise ValueError("actions")
        for n in f.BUDGETS:
            tab=panel["table"][str(n)]
            if set(tab)!=set(d["methods"]):raise ValueError("methods")
            panel["table"][str(n)]={k:tab[k]for k in d["methods"]}
    equal(a.summary(r),json.loads((folder/"races.json").read_bytes()))
    print("Verified",len(f.SYSTEMS),len(f.roster()),f.BUDGETS,a.REPS)
if __name__=="__main__":check(Path(sys.argv[1]),sys.argv[2])
