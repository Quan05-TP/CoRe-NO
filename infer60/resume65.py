"""Resume a finished source family after a post-fit receipt lookup failure.

Read-only for source files and logs. Run the existing design command only
for lanes with no progress in the original downstream stages. Append its
output to the design log. The previous order process still waits there for
the true design completion signal. Do not launch a second order process.
Use one CUDA_VISIBLE_DEVICES slot, holding its original advisory locks.
"""
from pathlib import Path
import sys
from . import match65,select65,learn65,ledger65
from reach53 import archive as ar


def check(home,slot):
    records=[]
    for name in match65.REFERENCE+select65.TRAIN:
        d=match65.verify(home,slot,name)
        records.append((name,d["file"]))
    assert len(records)==30
    return dict(slot=slot,verified=len(records),reference="Gradient",weights=dict(records))


def recover(home,dst,slot):
    assert dst.name=="receipt65a"
    root=home/dst
    for name in (learn65.DESIGN,ledger65.ORD):
        p=home/name/f"lane{slot}.log"
        if p.exists():
            log=p.read_text().strip()
            assert log in ("","reader65a-failure","design65a-failure"),log[-120:]
    f=home/match65.FRESH/f"lane{slot}.log"
    log=f.read_text()
    assert f"end {slot}\n"in log and log.count("complete ")==8
    assert "FileNotFoundError" in log and f"comparison65a/fit/ProfileMedian_{slot}.json" in log
    assert not (home/learn65.DESIGN/"time"/str(slot)/"source.json").exists()
    assert not (home/learn65.DESIGN/"fixed"/str(slot)/"source.json").exists()
    assert not (home/ledger65.ORD/str(slot)/"order.json").exists()
    ar.put(root/(str(slot)+".json"),check(home,slot))
    print("receipts",slot,30,flush=True)
    learn65.run(home,home/learn65.DESIGN,slot)
    print("choices_verified",slot,flush=True)
    print("recovered",slot,flush=True)


if __name__=="__main__":
    job,i,root=sys.argv[1:]
    recover(Path(root),Path(job),int(i))
