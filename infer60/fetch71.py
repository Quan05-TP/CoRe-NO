"""Time-resolved channel records. Download data only, on the compute host."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
from scipy.io import whosmat
from .vault68 import reserve
from reach53 import archive as ar

RECORD="10426148"
SOURCE="piv71a"
FILES={
  "RhHh_B.mat":(3158546987,"a8939f2141c5e90482d953dfdb150fc9"),
  "RhHh_NB.mat":(3161056469,"53ce081421845b66333bedfc9f37e835"),
  "RhHl_B.mat":(1751256948,"b40fe7a515f2c1187cffe82483468e96"),
  "RhHl_NB.mat":(1729634680,"95a810cd3c0cc06429a272ef932fc0fa"),
  "RlHl_B.mat":(1766390971,"184bbc5fbe7a2dd1b86c8d690da64108"),
  "RlHl_NB.mat":(1767884320,"658c84df81326d40fcb85ef60fc255ee")}


def acquire(folder,name,size,md5,record=RECORD):
    urls=["https://zenodo.org/records/"+record+"/files/"+name,
          "https://zenodo.org/api/records/"+record+"/files/"+name+"/content"]
    return reserve(folder,name,urls,size,md5)


def fetch(home):
    folder=home/SOURCE
    folder.mkdir(exist_ok=True)
    def job(name):
        rec=acquire(folder,name,*FILES[name])
        rec["headers"]=[[k,list(d),v] for k,d,v in whosmat(folder/name)]
        print(name,rec["headers"],flush=True)
        return name,rec
    with ThreadPoolExecutor(max_workers=3)as pool:
        doc=dict(pool.map(job,FILES))
    f=folder/"public.json"
    ar.put(f,doc)
    print("inventory",ar.stamp(f),flush=True)


if __name__=="__main__":fetch(Path(sys.argv[1]))
