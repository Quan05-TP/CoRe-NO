"""Rebuild the deployed code ZIP and verify every byte."""
from pathlib import Path
import sys, hashlib, zipfile

ROOT=Path(__file__).resolve().parent
CODE="930181fe381282fbbfedd16a8d35df4248fe17e3514ea6a40faf4df029ddc5f1"
PACKET="7434cbf972f62d674b5f9d95c86b0fd2facb9436fc31d8d62375d0bf1a51b9b5"


def main(path):
    pins=(ROOT/"pins.sha256").read_bytes()
    pins=pins.replace(b"\r\n",b"\n")
    assert hashlib.sha256(pins).hexdigest()==CODE
    members={}
    for line in pins.decode("ascii").splitlines():
        h,p=line.split("  ")
        data=(ROOT.parent/p).read_bytes()
        # Git may normalize text. Restore the committed deployment bytes.
        lf=data.replace(b"\r\n",b"\n")
        candidates=(data,lf,lf.replace(b"\n",b"\r\n"))
        data=next((v for v in candidates if hashlib.sha256(v).hexdigest()==h),None)
        assert data is not None,p
        members[p]=data
    members["pins.sha256"]=pins
    if not path.exists():
        with zipfile.ZipFile(path,"x",zipfile.ZIP_DEFLATED)as z:
            for name,data in sorted(members.items()):
                info=zipfile.ZipInfo(name,(2026,12,24,0,0,0))
                info.create_system=0
                z.writestr(info,data,zipfile.ZIP_DEFLATED,9)
    with zipfile.ZipFile(path)as z:
        assert set(z.namelist())==set(members)and z.testzip()is None
        assert all(z.read(k)==v for k,v in members.items())
    h=hashlib.sha256(path.read_bytes()).hexdigest()
    print(CODE,h,"identical packet"if h==PACKET else "same contents, different ZIP encoding")


if __name__=="__main__":
    main(Path(sys.argv[1]))
