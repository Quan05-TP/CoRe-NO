"""Checks on the common computation. No access to outcomes or grouping."""
import sys,json
from pathlib import Path
from hashlib import sha256
import numpy as np
from . import front as F, relay as T

INPUT = "4db4923576ad15ff9dc5eeed1c4301e370f947a7f05dd5ff385530bd2b3690d4"
INDEX = ("physics","expanded","finer")
PINS = {
    "Twelve": (
        "c28004732f0c1a6c00da031b2d1ad57fed0e5bfeb5ebb3fd36ca0c7f77b8ac03",
        "f1b091f2407d785542ea8a113a8841d30d5068941fd0fc1ca626c70f19a1dfb4",
        "6e748843115876cae3de28bf3c276a3b1545b56296e86dc303a9a9a43e02fd65",
        "9c7fdca2bd55defc645c884b6f2edb115d421ff58aff4d86375ae7d83e18761f"),
    "Thermal1Now": (
        "be7d09a7526acd6bf6441d9f0cd316bb1e1d6e4354960b59fe62530da9e3877e",
        "78e912fa9d0200095b85ef4d97f76b925f3800d9671becbc856352ff59449569",
        "65804948e73a8b16306bdaa89896ac3f126595c6ed29a4fcc6386edca79c2ce2",
        "a09c0cafdbaa0905321e95c3d4f076da44d17691883acbf09cf8814c4015c339")}


def verify(root,mode,pins,inputs):
    x = F.inputs(root,mode,inputs)
    totals = []
    for tag,pin in zip(INDEX,pins[:3]):
        d = root/tag/mode
        f = d/"manifest.json"
        if F.sha(f)!=pin:
            raise ValueError("uncommitted manifest")
        doc = json.loads(f.read_bytes())
        if tag=="physics":
            p = d/"pilot.npz"
            if doc["input"]!=inputs or doc["pilot"]!=F.sha(p):
                raise ValueError("pilot hash")
            with np.load(p,allow_pickle=False)as z:
                if str(z["input"])!=F.P.digest(x[:,:16]):
                    raise ValueError("pilot readings")
                pilot = [z["v"+str(i)]for i in range(4)]
                totals.append(float(z["cpu"]))
        elif doc["source"]!=pins[0]:
            raise ValueError("stale precomputation")
        want = [f"batch{j:05d}.npz"for j in range(0,len(x),F.CHUNK)]
        if [r[0]for r in doc["ledger"]]!=want:
            raise ValueError("alignment")
        for name,h,bill in doc["ledger"]:
            packet = d/name
            if h is None:
                if packet.exists() or tag!="finer" or bill:
                    raise ValueError("empty packet")
            elif h!=F.sha(packet) or bill<0. or not np.isfinite(bill):
                raise ValueError("packet hash")
        totals.append(sum(v[2]for v in doc["ledger"]))
    fees,hashes = [],[]
    for i in range(len(T.SEEDS)):
        T.network(root,mode,i)
        p = T.folder(root,mode,i,T.STEPS)/"library.json"
        hashes.append(F.sha(p))
        fees.append(sum(a[2]for a in json.loads(p.read_bytes())))
    if sha256("".join(hashes).encode()).hexdigest()!=pins[3]:
        raise ValueError("wrong weight library")
    return pilot,totals,fees


def check(root,expect=PINS,inputs=INPUT):
    if set(expect)!=set(T.B.MODES):
        raise ValueError("arrays")
    rows = [verify(root,m,expect[m],inputs)for m in T.B.MODES]
    if not all(np.array_equal(a,b)for a,b in zip(rows[0][0],rows[1][0])):
        raise ValueError("unequal pilot decisions")
    return rows


if __name__=="__main__":
    for m,(_,seconds,replica) in zip(T.B.MODES,check(Path(sys.argv[1]))):
        print(m,seconds,replica)
