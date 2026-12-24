"""Execute the H19 public scorer without indexing auxiliary witnesses as queries.

The frozen loader for the public task excludes 'equivalent' but also
needs to leave 'patch' to its dedicated reader. Its 768 cases have
an independent order. Filter this explicit field only inside the
public pull. Both witness readers, input verification, predictions,
scores, action rules and bootstrap procedures are unchanged.
"""
import sys
from pathlib import Path
from observatory import export_ragged as exporter
from observatory.h19 import outcomes,uncertainty as U


def separate(reader):
    def read(f):
        z=reader(f)
        if "patch" in z:
            n=len(U.PANELS)*U.SIZE
            if (Path(f).parent.name!="main" or z["patch"].shape!=(n,4,16) or
                    len(z["equivalent"])!=n or len(z["raw"])!=outcomes.B.QUERY_N):
                raise ValueError("witness dimensions")
            return {k:v for k,v in z.items() if k!="patch"}
        return z
    return read


def main(version,*args):
    if str(version)!="19":
        raise ValueError("H19 only")
    original=outcomes.read
    outcomes.read=separate(original)
    try:
        exporter.main("19",*args)
    finally:
        outcomes.read=original


if __name__=="__main__":
    main(*sys.argv[1:])
