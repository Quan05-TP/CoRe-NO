"""End-to-end invocation on an existing H116/H140 workspace.

Run from a shared storage root. The driver never publishes to a repository
or combines the sealed stages without the corresponding external identifier.
"""
from pathlib import Path
import sys,subprocess,os,concurrent.futures
from .registry import ar
from . import score150 as s,report150 as r,fore149 as f,kernel148 as k,choose145 as c

def task(module,folder,args,gpu=None):
    root=Path(folder)
    root.mkdir(exist_ok=True)
    dev=""if gpu is None else str(gpu)
    tag="_".join(str(a)[:14]for a in args)
    log=root/("exec_"+module+"_"+tag+".log")
    options=dict(os.environ,CUDA_VISIBLE_DEVICES=dev,OPENBLAS_NUM_THREADS="1",
                 OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1")
    with log.open("xb")as out:
        subprocess.run([sys.executable,"-Bu","-m","infer60."+module,folder,".",*map(str,args)],
                       stdout=out,stderr=subprocess.STDOUT,check=True,env=options)


def check(root,name,key):
    assert ar.stamp(Path(root)/name)==key


def four(module,root,node,before=(),after=(),gpu=True):
    n=int(node)
    assert n in (0,1)
    with concurrent.futures.ThreadPoolExecutor(4)as pool:
        jobs=[pool.submit(task,module,root,(*before,4*n+i,*after),i if gpu else None)for i in range(4)]
        for job in jobs:job.result()


def main(args):
    phase,*args=args
    if phase=="common":
        node,=args
        four("common146",f.common.ROOT,node,after=(8,),gpu=False)
        if node=="0":task("common146",f.common.ROOT,())
    elif phase=="fit":
        node,=args
        four("train145",c.tr.STAGE,node)
    elif phase=="select":
        assert not args
        task("audit146",c.SELECTION,("wait",))
    elif phase=="kernel":
        node,=args
        four("kernel148",k.ROOT,node)
    elif phase=="assemble":
        assert not args
        task("kernel148",k.ROOT,("collect",))
    elif phase in ("replay","predict"):
        node,key=args
        check(c.SELECTION,"weights.json",key)
        module,root=("dev151","replay151a")if phase=="replay"else("fore149",f.STAGE)
        four(module,root,node,after=(key,))
    elif phase in ("collect","seal"):
        key,=args
        check(c.SELECTION,"weights.json",key)
        if phase=="collect":task("dev151","replay151a",("summary",key))
        else:task("fore149",f.STAGE,("seal",key))
    elif phase=="score":
        node,key=args
        check(f.STAGE,"sealed.json",key)
        four("score150",s.STAGE,node,before=(key,),gpu=False)
    elif phase=="bootstrap":
        node,key=args
        check(f.STAGE,"sealed.json",key)
        four("report150",r.STAGE,node,after=(key,))
    elif phase=="verify":
        key,=args
        check(f.STAGE,"sealed.json",key)
        task("report150",r.STAGE,("summary",key))
    else:raise ValueError(phase)
    print("finished",phase,flush=True)


if __name__=="__main__":main(sys.argv[1:])
