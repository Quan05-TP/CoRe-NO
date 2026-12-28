"""Eight single-GPU lanes on one host or two four-GPU hosts, with two seals."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import argparse
import os
import subprocess
import sys
from .archive import get, stamp
from .catalogue import NAMES


def program(root, slot):
    """Training/evaluation DAG linearized on a single GPU. No targets."""
    return (
        ("schedule",root/"fit53a",slot,"none"),
        ("extra_fit",root/"fit53b",slot,root/"fit53a"),
        ("policy_fit",root/"design53a",slot,root/"fit53b","confirm",root/"fit53a","RelayPlain","Lift"),
        ("evaluate",root/"blind53a",slot,root/"design53a",root/"held53a",
         root/"fit53a",root/"fit53b",root/"buy53a"),
        ("supplement",root/"extra53a",slot,root/"blind53a",root/"held53a",
         root/"fit53a",root/"design53a")
    )


def devices(node, visible):
    slots = list(range(8)) if node=="all" else list(range(int(node)*4,int(node)*4+4))
    names = list(map(str,range(len(slots)))) if visible is None else visible.split(",")
    names = [k.strip() for k in names]
    if len(names)!=len(slots) or len(set(names))!=len(slots) or not all(names):
        raise ValueError("one distinct visible GPU required for each local slot")
    return list(zip(slots,names))


def invoke(device,*args,log=None):
    command = [sys.executable, "-Bu", "-m", "reach53."+args[0], *map(str,args[1:])]
    env = dict(os.environ,CUDA_VISIBLE_DEVICES=device,OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1",OMP_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1")
    print("launch",*command,flush=True)
    def run(out):
        subprocess.run(command,env=env,stdout=out,stderr=subprocess.STDOUT,check=True)
    if log is None:
        run(None)
        return
    log.parent.mkdir(exist_ok=True,parents=True)
    with log.open("a")as output:
        run(output)


def lane(root,slot,device):
    import fcntl
    with (root/f"pipeline-{slot}.lock").open("a")as handle:
        fcntl.flock(handle,fcntl.LOCK_EX | fcntl.LOCK_NB)
        for args in program(root,slot):
            folder=args[1]
            log=folder/f"lane{slot}.log"
            mark=f"end {slot}"
            if log.exists():
                if mark in log.read_text().splitlines():continue
                raise RuntimeError(f"check existing incomplete log and process before retrying {log}")
            invoke(device,*args,log=log)
            if mark not in log.read_text().splitlines():raise RuntimeError(log)


def cpu(root,slots,archive,source):
    panels=[panel for i,panel in enumerate(NAMES) if i in slots]
    name=f"cpu{slots[0]}.log"
    invoke("","predict",root/"iter53a","classical",root/"held53a",*panels,log=root/name)
    invoke("","legacy",root/"iter53a",root/"held53a",archive,source,*slots,log=root/name)


def train(root,node,archive,source):
    if not (root/"held53a").is_dir():raise FileNotFoundError(root/"held53a")
    if (root/"score53a"/"SEAL.json").exists():raise RuntimeError("use a fresh root")
    if (root/"answers53a").exists():raise RuntimeError("keep reference archive separate")
    ids=devices(node,os.environ.get("CUDA_VISIBLE_DEVICES"))
    slots=[slot for slot,_ in ids]
    for slot in slots:
        if not (archive/"models"/f"Cross_Lift_{slot}.pt").is_file():raise FileNotFoundError(archive)
    if not (source/"pins.sha256").is_file():raise FileNotFoundError(source)
    with ThreadPoolExecutor(max_workers=len(ids)+1)as pool:
        jobs=[pool.submit(lane,root,*q)for q in ids]
        jobs.append(pool.submit(cpu,root,slots,archive,source))
        for job in as_completed(jobs):job.result()


def seals(root):
    return root/"score53a"/"SEAL.json",root/"score53a"/"SUPP.json"


def seal(root):
    main,aux=seals(root)
    invoke("","audit",main,root/"held53a",root/"fit53a",root/"fit53b",root/"design53a",
           root/"blind53a",root/"buy53a",root/"iter53a")
    invoke("","supplement_check","seal",aux,main,stamp(main),root/"extra53a",root/"design53a")
    print("digests",stamp(main),stamp(aux),flush=True)
    costs(root)


def costs(root):
    main,aux=seals(root)
    invoke("","costs",root/"costs53a",main,aux,root/"fit53a",root/"fit53b",root/"design53a",
           root/"blind53a",root/"buy53a",root/"iter53a",root/"extra53a")


def check(root,h,a):
    main,aux=seals(root)
    if (h,a)!=(stamp(main),stamp(aux)) or get(aux)["primary"]!=h:
        raise ValueError("seal mismatch")
    return main,aux


def reduce_lane(root,slot,h,a):
    main,aux=check(root,h,a)
    log=root/"score53a"/f"reduce{slot}.log"
    invoke("","reduce",root/"reduced53a",slot,main,h,root/"answers53a",root/"blind53a",
           root/"buy53a",root/"iter53a",log=log)
    invoke("","supplement_check","reduce",root/"auxred53a",slot,main,aux,a,root/"extra53a",
           root/"buy53a",root/"answers53a",log=log)
    print("reduced",slot,flush=True)


def reduce(root,node,h,a):
    check(root,h,a)
    ids=devices(node,None)
    with ThreadPoolExecutor(max_workers=len(ids))as pool:
        jobs=[pool.submit(reduce_lane,root,i,h,a) for i,_ in ids]
        for job in as_completed(jobs):job.result()


def tables(root,h,a):
    check(root,h,a)
    for folder in ("reduced53a","auxred53a"):
        for k in range(8):
            for name in NAMES:
                for tick in ("time","fixed"):
                    q=root/folder/name/f"{k}_{tick}.json"
                    if not q.exists():raise FileNotFoundError(q)
    invoke("","tables",root/"results53a",root/"reduced53a",h)
    invoke("","supplement_check","tables",root/"auxout53a",root/"reduced53a",root/"auxred53a",h,a)


def main():
    if not __debug__:raise RuntimeError("checks require assertions enabled")
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    for name in ("train","seal","costs","reduce","tables"):
        s=sub.add_parser(name)
        s.add_argument("root",type=Path)
        if name in ("train","reduce"):s.add_argument("node",choices=["all","0","1"])
        if name=="train":
            s.add_argument("archive",type=Path)
            s.add_argument("source",type=Path)
        if name in ("reduce","tables"):
            s.add_argument("h")
            s.add_argument("a")
    values=vars(parser.parse_args())
    cmd=values.pop("command")
    {"train":train,"seal":seal,"costs":costs,"reduce":reduce,"tables":tables}[cmd](**values)


if __name__=="__main__":main()
