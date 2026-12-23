"""Prospective source and data inventory, checked on every launch."""
from pathlib import Path
from hashlib import sha256
import json
from . import panel

def digest(path):return sha256(path.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
def programs():
    base=Path(__file__).resolve().parent
    pin={}
    repo=base.parents[1]
    groups=("atlas","candidate","chronos","evolve","fieldcv","ident","latent","nextop",
            "observatory","pathway","phase","resolve","response","subspace","transit",
            "unified","zero423")
    for folder in groups:
        for f in sorted((repo/folder).rglob("*.py")):
            pin[f.relative_to(repo).as_posix()]=digest(f)
    for f in [base/"PROTOCOL.md",base/"geometry.json",base/"four.sh",base/"four.sh"]:
        pin[f.relative_to(repo).as_posix()]=digest(f)
    return pin

def inspect(root,stock):
    from ..h21.select import dump
    item=dict(programs=programs(),stock=stock,panel=panel.PANEL,manifests=panel.MANIFESTS)
    file=root/"inventory.json"
    if not file.is_file()and any(root.iterdir()):raise ValueError("unregistered inputs")
    dump(file,item)
    return panel.digest(file)

def verify(root,doc):
    file=root/"inventory.json"
    if panel.digest(file)!=doc["inventory"]:raise ValueError("inventory hash")
    item=json.loads(file.read_bytes())
    if item["programs"]!=programs()or item["stock"]!=doc["stock"]or item["panel"]!=panel.PANEL:
        raise ValueError("program/data drift")
    return item
