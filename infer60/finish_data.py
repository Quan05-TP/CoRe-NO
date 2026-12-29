"""Revalidate every reserved ID. Range cache only on jobs requiring recovery."""
from pathlib import Path
import fcntl
import time,sys
from . import data as d
from .data import ar


class Continued(d.Ranges):
    def __init__(self,base,stem,i):
        self.prefix=base/"resume60a"/f"{stem}{i:03d}"
        super().__init__(stem,i)

    def part(self,pos,n):
        file=self.prefix/f"b{pos}_{n}.bin"
        record=file.with_suffix(".json")
        if record.exists():
            meta=ar.get(record)
            q=file.read_bytes()
            assert len(q)==n and meta["url"]==self.url and ar.sha(q)==meta["hash"]
            self.chunks[f"{pos}:{n}"]=meta["hash"]
            return q
        data=super().part(pos,n)
        ar.write(file,data)
        ar.put(record,dict(url=self.url,hash=ar.sha(data)))
        return data


def refetch(home,s,i):
    meta=home/"raw60a"/f"{s}{i:03d}.json"
    if not meta.exists():
        reader=Continued(home,s,i)
        data,proof=(d.maxwell if s=="Maxwell" else d.pde)(reader,i,s)
        digest=ar.pack(meta.with_suffix(".npz"),**data)
        ar.put(meta,dict(stem=s,unit=i,url=reader.url,bytes=reader.size,proof=proof,
                         chunks=reader.chunks,stamp=digest))
    a=ar.get(meta)
    assert a["url"]==d.url(s,i)[0] and a["stamp"]==ar.stamp(meta.with_suffix(".npz"))


def run(folder,slot,home):
    # A two-dimensional record should not wait behind a large 3-D file.
    # Duplicate publication, if necessary, must match bit for bit.
    for s in d.STEMS:
        for i in range(slot,d.count(s),8):
            if not (home/"raw60a"/f"{s}{i:03d}.json").exists():
                print("resume",s,i,flush=True)
                refetch(home,s,i)
    for job in ("collect60a","retry60c"):
        p=home/job/f"lane{slot}.lock"
        if job=="retry60c" and not p.is_file():continue
        assert p.is_file()
        with p.open("rb")as f:fcntl.flock(f,fcntl.LOCK_EX)
    for s in d.PANELS:
        for i in range(slot,d.count(s),8):
            for it in range(4):
                try:
                    refetch(home,s,i)
                    break
                except OSError as e:
                    print("range",s,i,it,str(e)[:128],flush=True)
                    if it==3:raise
                    time.sleep(8.)
    ar.put(folder/f"verified{slot}.json",dict(slot=slot))
    if slot==0:
        for _ in range(2400):
            if all((folder/f"verified{j}.json").is_file()for j in range(8)):break
            time.sleep(6)
        d.seal(home)
    print("end",slot,flush=True)


if __name__=="__main__":run(Path(sys.argv[1]),int(sys.argv[2]),Path(sys.argv[3]))
