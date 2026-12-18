"""Fetch MIMONet SC data members by verified ranges without extracting code.

From the repository root with PYTHONPATH set to research423, run
python -B -m unified.fetch_sc development --cache CACHE --out READY
For post-commit evaluation only, run
python -B -m unified.fetch_sc scored --cache HOLDOUT_CACHE --out SCORE --commit COMMIT --sha256 DIGEST
The latter requires the evaluator's independently retained prediction
manifest digest. The caller verifies its completeness before that command.
"""
import argparse
import hashlib
from pathlib import Path
import concurrent.futures
import sys

from zero423 import public_data as z


PUBLIC = ('share/trunk_input.npz','training/train_branch_input.npz',
          'test/test_branch_input.npz','training/train_target.npz')
HELD = 'test/test_target.npz'


def fetch(paths,cache,out,workers):
    cache.mkdir(parents=True,exist_ok=True)
    out.mkdir(parents=True,exist_ok=True)
    index = z.manifest(cache,'mimo')
    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        for key in paths:
            name = 'Subchannel/data/'+key
            offset,m = index[name]
            path = out/Path(key).name
            if not path.exists():
                # Exact known local extra length in this pinned ZIP. In
                # particular no read of the held-out target's byte interval
                # occurs while fetching any of the development members.
                end = offset+30+len(name.encode())+48+m.compress_size
                if key!=HELD and not (end<=2924943344 or offset>=2961763819):
                    raise ValueError('unexpected archive member overlap')
                requests = [(i,min(i+4194304,end)) for i in range(offset,end,4194304)]
                chunks = list(pool.map(lambda pair:z.get_range(cache,'mimo',*pair),requests))
                z.unpack(path,m,chunks)
            z.check_member(path,m)
            print(key,z.digest(path),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('development','scored'))
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--cache',required=True,type=Path)
    parser.add_argument('--workers',default=4,type=int)
    parser.add_argument('--commit',type=Path)
    parser.add_argument('--sha256')
    a = parser.parse_args()
    if a.mode=='development':
        from unified.public_new import prepare
        fetch(PUBLIC,a.cache,a.cache,a.workers)
        prepare(a.cache,a.out)
    else:
        if (not a.commit or not a.commit.is_file() or a.commit.is_symlink()
                or not a.commit.stat().st_size or z.digest(a.commit)!=a.sha256):
            raise ValueError('supply the verified prediction manifest and its fixed digest')
        fetch((HELD,),a.cache,a.out,a.workers)


if __name__=='__main__':
    main()
