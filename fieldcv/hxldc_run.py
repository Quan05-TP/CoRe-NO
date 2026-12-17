"""Reproduce HX and LDC diagnostics on the existing Atlas development views."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[name]='1'
import argparse
from pathlib import Path
from time import perf_counter
import csv
import json
import numpy as np
from . import block_data, anchor_panel
from .hxldc_operator import predict
from .study import error

SEEDS=(1103,1109,1117,1123,1129,1151,1153,1163,1171,1181,
       1201,1213,1217,1223,1229,1231,1237,1249)


def run(root,out,seeds,tasks):
    out.mkdir(exist_ok=False,parents=True)
    plan=dict(tasks=tasks,seeds=seeds,steps=320,n=16,width=[.25,.5],
              primary=['end_fold_point_wall','end_fold_point_wall_long'],threads=1)
    (out/'plan.json').write_text(json.dumps(plan))
    with (out/'rows.csv').open('x',newline='') as f:
        writer=None
        for task in tasks:
            for seed in seeds:
                for width in (.25,.5):
                    for design in ('fixed','complement'):
                        for a,loader in enumerate((block_data.load_block,anchor_panel.panel)):
                            s,z,y,sd,g,meta=loader(task,root,root,seed,16,design,width)
                            t=perf_counter()
                            results=list(predict(s,z,meta['geometry']['axis'],a))
                            elapsed=perf_counter()-t
                            for arm,pred in results:
                                if pred.shape!=y.shape:raise ValueError('shape error')
                                loss,_=error(pred,y,z['w'],sd,g)
                                row=dict(task=task,seed=seed,width=width,design=design,anchors=a,
                                         axis=meta['geometry']['axis'],upper=meta['geometry']['upper'],
                                         groups=meta['validation_groups'],objects=len(y),arm=arm,
                                         rmse=loss,seconds_total=elapsed)
                                if writer is None:
                                    writer=csv.DictWriter(f,fieldnames=list(row))
                                    writer.writeheader()
                                writer.writerow(row)
                print(task,seed,round(elapsed,3),flush=True)
                f.flush()
    (out/'complete').write_text('ok')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--seeds',type=int,nargs='+',default=SEEDS)
    p.add_argument('--tasks',choices=('HX','LDC'),nargs='+',default=('HX','LDC'))
    a=p.parse_args()
    run(a.root,a.out,a.seeds,a.tasks)


if __name__=='__main__':
    main()
