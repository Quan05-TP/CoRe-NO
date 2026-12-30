"""Repeat H69 service measurements in a distinct run directory.

On the cluster the executed artifact was service69.py with just the
three path substitutions below, stored alongside the first timing run.
The official numbers are the isolated rerun.
"""
import sys
from pathlib import Path
from . import service69 as svc


def main():
    job,slot,home=sys.argv[1:]
    svc.configure()
    svc.RUN="quiet69a"
    if job=="collect":
        svc.collect(Path(home),report_dir="quietreport69a",prefix="quiet69_")
    else:
        assert job==svc.RUN
        svc.run(Path(home),int(slot))
        print("end",slot,flush=True)


if __name__=="__main__":main()
