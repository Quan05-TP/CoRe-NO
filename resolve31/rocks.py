"""Local curators only. Pin CC BY 4.0 media and validate every downloaded byte."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from observatory.h15.ranges import sha,put
from inverse29.periodic import pull

BASE="https://huggingface.co/datasets/shaowinw/seismic-benchmark-models/resolve/f1268a05f187e3ada377c554bc5e63df010835db/"
FILES={
 "Viking":("viking_graben_line12/derived/viking_initial_vp_12.5m.npy",5849728,
           "ffaa4bb07d9a91fe475e4ecee5232a9b977a1f57d5966e2aaee55e069aa2dea6"),
 "Marmousi":("marmousi2_elastic/elastic-marmousi-model.tar.gz",153722387,
             "b6fe8d10ce6a6dfadf203a8d0e1a040ce9f2c6cb52c1366193d35113d61797fe"),
 "Overthrust":("overthrust_3d/Overthrust_3D_CD1.tar.gz",174960038,
               "7c10f9aa29beab25a40fc0cccede6631284bc2fa7e45a3511dbdceba8f5cf246")}


def archive(root,name,workers):
    item,n,digest=FILES[name]
    path=root/"models"/Path(item).name
    if not path.exists():
        def get(i):return pull(BASE+item,i,min(1<<22,n-i),n)
        with ThreadPoolExecutor(workers)as pool:
            data=b"".join(pool.map(get,range(0,n,1<<22)))
        assert len(data)==n and sha(data)==digest
        put(path,data)
        del data
    assert path.stat().st_size==n and sha(path.read_bytes())==digest
    print(name,n,digest,flush=True)
    return path


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("workers",type=int)
    args=parser.parse_args()
    for key in FILES:archive(args.root,key,args.workers)
