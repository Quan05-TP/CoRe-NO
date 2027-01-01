"""Replay H175--186 on both A800 nodes. Keep prediction and scoring separate."""
from pathlib import Path
import sys
from .launch150 import task,four,check
from . import bases176 as b,control176 as c,predict178 as p,predict185 as z


def main(argv):
    phase,*args=argv
    if phase=="bases":
        node,=args
        check(b.INPUT,"inventory.json",b.KEY)
        kind="spectral"if node=="0"else"classic"
        four("bases176",b.ROOT,node,after=(kind,),gpu=kind=="spectral")
    elif phase=="controls":
        node,=args
        check(b.INPUT,"inventory.json",b.KEY)
        four("control176",c.STAGE,node)
    elif phase=="freeze":
        assert not args
        task("control176",c.STAGE,("summary",))
        print("controls",p.ar.stamp(Path(c.STAGE)/"sealed.json"))
    elif phase=="earlier":
        node,=args
        check(c.STAGE,"sealed.json",p.LOCK)
        four("predict178",p.STAGE,node)
    elif phase=="lock":
        assert not args
        task("predict178",p.STAGE,("summary",))
        print("earlier",p.ar.stamp(Path(p.STAGE)/"sealed.json"))
    elif phase=="predict":
        node,=args
        check(p.STAGE,"sealed.json",z.LOCK)
        four("predict185",z.STAGE,node)
    elif phase=="seal":
        assert not args
        task("predict185",z.STAGE,("summary",))
        print("predictions",p.ar.stamp(Path(z.STAGE)/"sealed.json"))
    elif phase=="score":
        node,key=args
        check(z.STAGE,"sealed.json",key)
        four("score186","score186a",node,after=(key,))
    elif phase=="report":
        key,=args
        check(z.STAGE,"sealed.json",key)
        task("score186","score186a",("summary",key))
    else:raise ValueError(phase)
    print("finished",phase,flush=True)


if __name__=="__main__":main(sys.argv[1:])
