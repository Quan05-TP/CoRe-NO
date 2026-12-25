"""Rebuild the deployed code ZIP and verify every byte."""
from pathlib import Path
import sys, hashlib, zipfile

ROOT=Path(__file__).resolve().parent
CODE="c70265a2b788cb582aa692daa0df35c1960ae24bff933825cf1f74a30799a1f4"
PACKET="99edc61de7df520f092015de849a031d28954ca150a18a4f565b22bd409186b4"


def main(path,version="forecast"):
    if version not in ("forecast","score"):
        raise ValueError(version)
    scoring = version=="score"
    code="7452e4c26f745faa35f3ca81d5f71480774c492642f1bbfe6e45dc6b13b05357" if scoring else CODE
    packet="4d406772e6361c0648795eed1c02047d6b95784bf3803eb6601242b11e7631b2" if scoring else PACKET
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
            for name,data in members.items():
                info=zipfile.ZipInfo(name,(2026,12,25,14,0,0) if scoring else (2026,12,25,13,40,30))
                info.create_system=0
                z.writestr(info,data,zipfile.ZIP_DEFLATED,7)
    with zipfile.ZipFile(path)as z:
        assert set(z.namelist())==set(members)and z.testzip()is None
        assert all(z.read(k)==v for k,v in members.items())
    h=hashlib.sha256(path.read_bytes()).hexdigest()
    print(code,h,"identical packet"if h==packet else "same contents, different ZIP encoding")


if __name__=="__main__":
    main(Path(sys.argv[1]),*sys.argv[2:])
