"""Package the post-commit NumPy reducer without any other modules or data."""
from pathlib import Path
from . import records as R,scoring as S

FILES=("__init__","protocol","records","seal","custody","scoring")


def build(dest):
    folder=Path(__file__).parent
    data={}
    for s in FILES:
        code=(folder/(s+".py")).read_bytes().replace(b"\r\n",b"\n")
        name="design43/"+s+".py"
        compile(code,name,"exec")
        data[name]=code
    pins="".join(R.sha(v)+"  "+k+"\n"for k,v in sorted(data.items())).encode()
    data["pins.sha256"]=pins
    h=R.sha(pins)
    f=dest/("Readout43"+h[:10]+".zip")
    R.save(f,data)
    print(f.name,h,R.checksum(f),S.digest(),flush=True)
    return f,h


if __name__=="__main__":
    import sys
    build(Path(sys.argv[1]))
