"""Download the two-stage porous flow movies from the public release."""
import sys,zipfile,hashlib
from pathlib import Path
import requests
from design43 import records as R
from interval46 import acquire as A

N=3557401021
URL=A.BASE+"17529345/files/SIMULATIONS_A.zip/content"
MD="0d380b61025ee4a5e2bc3014de36f061"
CATALOG="ee60414ac11b8bfc03351e6df5e91849ca456a98e1f2e5f3250ce4587982ca35"


def download(home):
    root=home/"fields47"
    root.mkdir(exist_ok=True)
    path=root/"SIMULATIONS_A.zip"
    with requests.Session()as s:A.get(s,URL,0,N,path,N)
    h=hashlib.md5()
    with path.open("rb")as f:
        for chunk in iter(lambda:f.read(1048576),b""):h.update(chunk)
    assert h.hexdigest()==MD
    with zipfile.ZipFile(path)as z:
        files=[(a.filename,a.file_size,a.header_offset,a.compress_size,a.CRC,a.compress_type)
               for a in z.filelist if a.filename.endswith(".h5")]
    assert len(files)==30 and R.pin(files)==CATALOG
    d=dict(source=URL,md5=MD,sha=R.checksum(path),header=CATALOG)
    R.put(path.with_suffix(".json"),R.encode(d))
    print("verified",path.stem,d["sha"],flush=True)
    return path,d


if __name__=="__main__":download(Path(sys.argv[1]).resolve())
