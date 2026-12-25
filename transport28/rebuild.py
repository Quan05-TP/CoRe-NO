"""Rebuild the deployed code ZIP and verify every byte."""
from pathlib import Path
import sys, hashlib, zipfile

ROOT=Path(__file__).resolve().parent
CODE="c7e0fc82868e4f1407ded7676c555f893ce46672feb936b8580b738509798915"
PACKET="cfa74ba423372501e6319a2623f719de37a2ffc399be6abea1235764861a706f"


def main(path,version="forecast"):
    if version not in ("forecast","score"):
        raise ValueError(version)
    scoring = version=="score"
    code="c14d5b89494283a8b4aaa3226e4f6730e5837c9eba828a41eec6fce207d29934" if scoring else CODE
    packet="1f78e6f6c686b6a280286b1a1f2dc7b6352515a825b69bffab5a2d54d2c5c858" if scoring else PACKET
    pins=(ROOT/("score.sha256" if scoring else "pins.sha256")).read_bytes()
    pins=pins.replace(b"\r\n",b"\n")
    assert hashlib.sha256(pins).hexdigest()==code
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
    print(code,h,"identical packet"if h==packet else "same contents, different ZIP encoding")


if __name__=="__main__":
    main(Path(sys.argv[1]),*sys.argv[2:])
