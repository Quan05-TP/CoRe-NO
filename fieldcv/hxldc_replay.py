"""Repeat only previously selected development baseline names on new reference draws."""
import csv
from time import perf_counter
from .hxldc_run import argparse, Path, block_data, anchor_panel, error
from . import anchor_controls, block_legacy, block_bridge, block_range


def comparator(s,z,axis,arm,anchored):
    if anchored:
        source=anchor_controls.anchored(s,z,0)
    elif arm in block_legacy.ARMS:
        source=block_legacy.controls(s,z,0)
    elif arm in block_range.ARMS:
        source=block_range.fit(s,z,0,axis)
    else:
        source=block_bridge.evaluate(s,z,0,axis)
    return next(pred for name,pred,_ in source if name==arm)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','out','history'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--seeds',type=int,nargs='+',required=True)
    p.add_argument('--task',choices=('HX','LDC'),required=True)
    a=p.parse_args()
    with a.history.open() as f:
        history=[r for r in csv.DictReader(f) if r['task']==a.task]
    assert len(history)==8
    with a.out.open('x',newline='') as f:
        writer=None
        for seed in a.seeds:
            for h in history:
                anchored=int(h['anchors'])
                width=float(h['width'])
                design=h['design']
                loader=anchor_panel.panel if anchored else block_data.load_block
                s,z,y,sd,g,m=loader(a.task,a.root,a.root,seed,16,design,width)
                start=perf_counter()
                est=comparator(s,z,m['geometry']['axis'],h['best'],anchored)
                t=perf_counter()-start
                if est.shape!=y.shape or t>60:raise ValueError('budget or shape')
                loss,_=error(est,y,z['w'],sd,g)
                row=dict(task=a.task,width=width,design=design,anchors=anchored,seed=seed,
                         objects=len(y),groups=m['validation_groups'],arm=h['best'],rmse=loss,
                         axis=m['geometry']['axis'],upper=m['geometry']['upper'],seconds_total=t)
                if writer is None:
                    writer=csv.DictWriter(f,fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
            f.flush()
            print(a.task,seed,flush=True)


if __name__=='__main__':
    main()
