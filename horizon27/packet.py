"""Rebuild the deployed code ZIP and verify every byte."""
from pathlib import Path
import sys, hashlib, zipfile

ROOT=Path(__file__).resolve().parent
CODE="2400d0c9895e084ce67fd719ef5179e87ab91f1247d10d1bff89778d3580e7eb"
PACKET="27cbf81b9db6f23589b82ad47bfa70a51cca2a5cd043378524f3effb977a41c5"


def main(path,version="forecast"):
    if version not in ("forecast","score"):
        raise ValueError(version)
    scoring = version=="score"
    code="746f8c2ad237717833d61eaf11dacf2e9d29d6d47826b0978aa08e566d16102e" if scoring else CODE
    packet="5074bf6c39cd9a8b536d82cfe26159151d38c4f61c72e3af07a8420ef4103cbb" if scoring else PACKET
    pins=(ROOT/("score.sha256" if scoring else "pins.sha256")).read_bytes()
    pins=pins.replace(b"\r\n",b"\n")
    assert hashlib.sha256(pins).hexdigest()==code
    members={}
    for line in pins.decode("ascii").splitlines():
        h,p=line.split("  ")
        data=(ROOT.parent/p).read_bytes()
        # Git may normalize text. Restore the committed deployment bytes.
        lf=data.replace(b"\r\n",b"\n")
        # The first deployment also included the unused initial scorer.
        # Restore those exact two files for archival verification only.
        if not scoring and p.endswith("/score.py"):
            lf=lf.replace(b"    # Use the same contiguous reduction order for zero-minus-label and label.\n",b"")
            lf=lf.replace(b"label = np.ascontiguousarray(y[:,I.CORE])",b"label = y[:,I.CORE]")
        if not scoring and p.endswith("/simulation.py"):
            a=lf.index(b"    # Column gathering")
            b=lf.index(b"    a = np.zeros((8,A.N,2))",a)
            lf=lf[:a]+lf[b:]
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
