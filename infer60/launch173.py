"""Replay H171-174 in a prepared shared workspace with explicit seal checks."""
from pathlib import Path
import sys,concurrent.futures
from .launch150 import task,four,check
from . import bases171 as b,control171 as c,predict172 as p


def main(argv):
    phase,*args=argv
    if phase=="bases":
        node,=args
        check(b.INPUT,"inventory.json",b.KEY)
        with concurrent.futures.ThreadPoolExecutor(2)as pool:
            jobs=[pool.submit(four,"bases171",b.ROOT,node,after=(mode,),gpu=mode=="spectral")
                  for mode in ("classic","spectral")]
            for job in jobs:job.result()
    elif phase=="controls":
        node,=args
        check(b.INPUT,"inventory.json",b.KEY)
        four("control171",c.STAGE,node)
    elif phase=="freeze":
        assert not args
        task("control171",c.STAGE,("summary",))
        print("controls",p.ar.stamp(Path(c.STAGE)/"sealed.json"))
    elif phase=="predict":
        node,=args
        check(c.STAGE,"sealed.json",p.LOCK)
        four("predict172",p.STAGE,node)
    elif phase=="seal":
        assert not args
        task("predict172",p.STAGE,("summary",))
        print("predictions",p.ar.stamp(Path(p.STAGE)/"sealed.json"))
    elif phase=="score":
        node,key=args
        check(p.STAGE,"sealed.json",key)
        four("score173","score173a",node,after=(key,))
    elif phase=="report":
        key,=args
        check(p.STAGE,"sealed.json",key)
        task("score173","score173a",("summary",key))
    elif phase=="stress":
        node,=args
        four("law174","law174a",node)
    elif phase=="collect":
        assert not args
        task("law174","law174a",("summary",))
    else:raise ValueError(phase)
    print("finished",phase,flush=True)


if __name__=="__main__":main(sys.argv[1:])
