"""Rebuild the deployed code ZIP and verify every byte."""
from pathlib import Path
import sys, hashlib, zipfile

ROOT=Path(__file__).resolve().parent
CODE="230ffddfa96769550e5d2ff7c9c8ac4736d795779649a2ccddad7a74e7f45788"
PACKET="2a90493efc2fd4a16350d5c65ca936157b843966924f5986b3703d60da7ca875"


def main(path,version="forecast"):
    if version not in ("forecast","score"):
        raise ValueError(version)
    scoring = version=="score"
    code="6527706e9dd7f43e6a9b4f56a3173f3732fa78bad60a26e525703f6b9eef186b" if scoring else CODE
    packet="c25f96a53102eff1fae19978295343f9b4bcb0d3dc64328043075d566a61149a" if scoring else PACKET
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
