"""Compile seven benchmark input streams atomically, never materializing dense source answers."""
from __future__ import annotations
import argparse
import hashlib
import io
import json
from pathlib import Path
import tempfile
import numpy as np
from .public_fetch import acquire
from .public_prior import SPLITS,air,mimo,lake
from .public_olbc import olbc
from .public_cy import cylinder
from zero423.other_data import digest

COUNTS={'LDC':(3159,790,988),'HX':(1082,154,310),'Lake':(2954,963,748),
        'AR':(454,50,496),'EL':(7604,844,256),'PO':(7604,844,256),'CY':(16000,1600,1600)}
CHANNELS={'LDC':3,'HX':4,'Lake':1,'AR':4,'EL':2,'PO':1,'CY':2}
CANDIDATES={'AR':(32,1),'CY':(16,32)}


def check_counts(task,counts):
    for part,limit in zip(SPLITS,COUNTS[task]):
        n=counts[part]
        if n==limit or (task=='Lake' and part!='test' and 1<n<=limit):
            continue
        raise ValueError(f'{task}/{part}: {n} samples, expected {limit}')


def verify(path):
    report=json.loads((path/'provenance.json').read_text(encoding='utf8'))
    current=compiler_hash()
    pins=report.get('compiler_sha256',{})
    # The initial local legacy release differs in verification, not encoding.
    # A correction to the OLBC boundary filter does not invalidate Lake/HX/LDC.
    needed={'public.py','public_prior.py'} if path.name in ('Lake','HX','LDC') else set(current)
    compatible=all(pins.get(k)==current[k] for k in needed)
    # v1.1 changes only the minimum support check for full CY test meshes.
    # Keep the exact v1 compiler digest in existing non-CY data receipts.
    if path.name!='CY' and pins.get('public.py')=='37daf507533613103f9f9a562bdae38015e8043029db33666cbdf6510179c0a2':
        compatible=all(pins.get(k)==current[k] for k in needed-{'public.py','public_cy.py'})
    if path.name in ('Lake','HX','LDC') and pins.get('public.py')=='b48c3530d18faa2c4d3102b8aa239a3507a5cd1df4be019acb3045197290041e':
        compatible=pins.get('public_prior.py')==current['public_prior.py']
    if report['task']!=path.name or not compatible:
        raise ValueError(f'wrong task or changed data compiler: {path}')
    counts={}
    for part in SPLITS:
        files=sorted((path/part).glob('*.npz'))
        counts[part]=len(files)
        expected=report['samples_sha256'][part]
        if len(files)!=len(expected) or any(digest(f)!=expected.get(f.name) for f in files):
            raise ValueError(f'file digest mismatch: {path}/{part}')
    check_counts(path.name,counts)
    return counts


def compiler_hash():
    files=sorted(Path(__file__).parent.glob('public*.py'))
    return {p.name:digest(p) for p in files if not p.name.endswith('_test.py')}


class Writer:
    def __init__(self,path,task):
        self.path,self.task=path,task
        self.groups={p:set() for p in SPLITS}
        self.hashes={p:{} for p in SPLITS}
        for p in SPLITS:
            (path/p).mkdir(parents=True)

    def emit(self,part,key,*,group,x,q,y,w,sx=None,sy=None,**extra):
        if sx is None and sy is None:
            sx,sy=np.empty((0,2)),np.empty((0,1))
        x,q,y,w,sx,sy=[np.asarray(a,'f4') for a in (x,q,y,w,sx,sy)]
        k,t=CANDIDATES.get(self.task,(0,1))
        if (not group or not len(x) or x.shape!=(len(x),8) or not len(q) or q.shape!=(len(q),2)
                or y.shape!=(len(q),CHANNELS[self.task]) or w.shape!=(len(q),)
                or w.min()<0 or w.sum()<=0 or sx.shape!=(k,2) or sy.shape!=(k,t)
                or len(np.unique(sx,axis=0))!=k):
            raise ValueError(f'invalid dimensions or duplicate sensor in {self.task}/{part}/{key}')
        if not all(np.isfinite(a).all() for a in (x,q,y,w,sx,sy)) or not all(
                ((0<=a)&(a<=1)).all() for a in (x[:,:2],q,sx)):
            raise ValueError('invalid data or coordinates')
        if any(group in self.groups[s] for s in SPLITS if s!=part):
            raise ValueError('group crossed split')
        if 'y8' in extra and (not np.isfinite(extra['y8']).all() or extra['y8'].shape!=y.shape):
            raise ValueError('invalid CY forecast target')
        if any(np.asarray(a).dtype.hasobject for a in extra.values()):
            raise ValueError('unsafe sample member')
        self.groups[part].add(group)
        buf=io.BytesIO()
        np.savez(buf,x=x,q=q,y=y,w=w,sx=sx,sy=sy,group=str(group),**extra)
        sample=self.path/part/(key+'.npz')
        with sample.open('xb') as f:
            f.write(buf.getbuffer())
        self.hashes[part][sample.name]=hashlib.sha256(buf.getbuffer()).hexdigest()

    def finish(self,report):
        counts={s:len(d) for s,d in self.hashes.items()}
        check_counts(self.task,counts)
        report.update(task=self.task,counts=counts,groups={s:len(d) for s,d in self.groups.items()},
                      samples_sha256=self.hashes,compiler_sha256=compiler_hash())
        (self.path/'provenance.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',
                                                 encoding='utf8')
        return counts


def compile_task(a,task):
    dest=a.root/task
    if dest.exists() or a.verify_only:
        return verify(dest)
    a.root.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=a.root) as tmp:
        staging=Path(tmp)/task
        w=Writer(staging,task)
        if task in ('HX','LDC','Lake'):
            if a.legacy is None:
                raise ValueError('pass --legacy path/to/zero423/data')
            report=(lake(a.legacy/'LK',w.emit) if task=='Lake' else
                    mimo(task,a.legacy/task,w.emit))
        else:
            if a.raw is None:
                raise ValueError('pass --raw path/to/raw')
            hashes=acquire(a.raw,[task],a.workers,a.download,a.air)
            if task=='AR':
                report=air(a.air or a.raw/'Dataset',w.emit)
            elif task=='CY':
                report=cylinder(a.raw,w.emit)
            else:
                report=olbc(task,a.raw,w.emit)
            report['raw_sha256']=hashes
        counts=w.finish(report)
        staging.rename(dest)
    return counts


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',required=True,type=Path)
    p.add_argument('--raw',type=Path)
    p.add_argument('--legacy',type=Path)
    p.add_argument('--air',type=Path)
    p.add_argument('--tasks',nargs='+',choices=list(COUNTS),default=list(COUNTS))
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--download',action='store_true')
    p.add_argument('--verify-only',action='store_true')
    a=p.parse_args()
    for task in a.tasks:
        print(task,compile_task(a,task),flush=True)


if __name__=='__main__':
    main()
