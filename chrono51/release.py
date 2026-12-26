"""Bounded reduction of one experiment batch. Wait for every prediction."""
import sys,time,traceback
from pathlib import Path
from . import audit as A,forward as F
from design43 import records as R


def ready(home,key):
    folder=F.root(home,A.CODE)/key
    done=sum((folder/str(i)/"complete.json").is_file()for i in range(8))
    simple=sum((folder/"-1"/p/"Simple_static.json").is_file()for p in F.U.LAYOUTS)
    return (done,simple)


def release(home,keys,deadline):
    todo=dict.fromkeys(keys)
    assert len(keys)==len(todo)and all(k in F.COUNTS for k in keys)
    problems=[]
    while todo:
        for key in list(todo):
            status=ready(home,key)
            if status!=todo[key]:
                print("inventory",key,*status,int(time.time()),flush=True)
                todo[key]=status
            if status!=(8,1):continue
            try:
                stamp=home/("Summary51"+key+".zip")
                if stamp.is_file():
                    sha=R.checksum(stamp)
                    h,_=A.receive(stamp,sha)
                    assert h["record"]==A.commit(home,key)
                    print("verified",key,sha,flush=True)
                else:A.score(home,key)
            except Exception:
                traceback.print_exc()
                problems.append(key)
            del todo[key]
        if not todo:break
        if time.monotonic()>=deadline:raise TimeoutError(todo,problems)
        time.sleep(7)
    if problems:raise RuntimeError(problems)
    print("complete",keys,int(time.time()),flush=True)


if __name__=="__main__":
    F.U.pinned(Path(sys.argv[1]).resolve(),sys.argv[2])
    release(Path(sys.argv[1]).resolve(),sys.argv[3:],time.monotonic()+8800)
