"""Pinned public test artifacts. Read only numbers, never execute archive code."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import sys
from .vault68 import reserve,read_part,digest
from reach53 import archive as ar

SOURCE="reserve70a"
ROOT="https://zenodo.org/records/"
FILES={
 "WAVE_FNO.zip":("7272136",681048652,"aba70203ac762eaddb607246483d5f5a"),
 "Testing_split.z01":("18889216",1073741824,"fdf08294c64005fac0e01fb737b20d74"),
 "Testing_split.z02":("18889216",1073741824,"af33bcab43155e74dc356186961afd06"),
 "Testing_split.zip":("18889216",497639226,"52b7fd4d572b27b9c83fcf019b3c7b77")}


def fetch(home):
    root=home/SOURCE
    root.mkdir(exist_ok=True)
    def job(f):
        record,size,md5=FILES[f]
        uri=ROOT+record+"/files/"+f
        urls=[uri,"https://zenodo.org/api/records/"+record+"/files/"+f+"/content"]
        path=root/f
        reserve(root,f,urls,size,md5)
        assert path.stat().st_size==size and digest(path,"md5")==md5
        h=ar.stamp(path)
        print("verified",f,h,flush=True)
        return f,dict(record=record,md5=md5,size=size,sha=h)
    with ThreadPoolExecutor(max_workers=4)as pool:
        d=dict(pool.map(job,FILES))
    ar.put(root/"public.json",d)
    print("inventory",ar.stamp(root/"public.json"),flush=True)


if __name__=="__main__":fetch(Path(sys.argv[1]))
