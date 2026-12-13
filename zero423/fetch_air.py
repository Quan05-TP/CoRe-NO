"""Acquire the original preprocessed AirfRANS ZIP. Does not launch a training job."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import tempfile
import time
import zipfile

URL = "https://data.isir.upmc.fr/extrality/NeurIPS_2022/Dataset.zip"
SIZE, START, EXPANDED = 10029067577, 10028357899, 15033455903
DIRECTORY_HASH = "47c8ef972f2d25a54c9082ed1688106f9945365879ce5f157eb72f4a72ea8a8e"
MANIFEST_HASH = "3d1320005bcf3d94df80df2bf8338dd6ce6d394c6beafa14849b4ce1de7def13"
CASE = re.compile(r"airFoil2D_SST(?:_-?\d+(?:\.\d+)?){5,6}")


def check(flag, message):
    if not flag:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(4*1024*1024), b""):
            h.update(b)
    return h.hexdigest()


def fetch(path,archive_only=False):
    import requests
    check(not path.is_symlink(), "refusing symbolic link")
    if path.exists():
        check(path.stat().st_size==SIZE, "wrong cached zip length")
        return
    part = path.with_suffix(".zip.part")
    check(not part.is_symlink(),"refusing symbolic link")
    with requests.Session() as session, part.open("ab") as f:
        check(f.tell()<=SIZE,"oversized cache")
        check(shutil.disk_usage(path.parent).free>SIZE-f.tell()+(0 if archive_only else EXPANDED)+1000000000,"not enough disk")
        failures = 0
        while f.tell()<SIZE:
            lo = f.tell()
            hi = min(SIZE,lo+16*1024*1024)-1
            headers={"Accept-Encoding":"identity","Range":f"bytes={lo}-{hi}"}
            try:
                with session.get(URL,headers=headers,timeout=(20,120),stream=True) as response:
                    response.raise_for_status()
                    check(response.url.startswith("https://"),"refusing HTTPS downgrade")
                    check(response.status_code==206 and
                          response.headers.get("Content-Range")==f"bytes {lo}-{hi}/{SIZE}",
                          "unexpected range, rerun on a network supporting HTTP Range")
                    for chunk in response.iter_content(1<<20):
                        check(f.tell()+len(chunk)<=hi+1,"response exceeded range")
                        f.write(chunk)
                    check(f.tell()==hi+1,"incomplete range")
                    f.flush()
                    print("AirfRANS",f.tell(),"/",SIZE,flush=True)
                failures = 0
            except requests.RequestException as err:
                failures += 1
                if failures>5:
                    raise RuntimeError(f"request failed: {type(err).__name__}, rerun to resume") from None
                time.sleep(2**failures)
    os.replace(part,path)


def safe_member(entry):
    name=entry.filename
    mode = entry.external_attr>>16
    check(entry.orig_filename==name and stat.S_IFMT(mode) in (0,stat.S_IFREG,stat.S_IFDIR),"special file")
    check(not entry.flag_bits & 1 and entry.file_size<=18_000_000,"encrypted or oversized entry")
    if name in ("Dataset/","Dataset/manifest.json"):
        return
    parts=name.split("/")
    check(len(parts)==3 and parts[0]=="Dataset" and CASE.fullmatch(parts[1]),"unexpected archive path")
    check((entry.is_dir() and parts[2]=="") or parts[2] in
          [parts[1]+ext for ext in ("_aerofoil.vtp","_internal.vtu","_freestream.vtp")],
          "unexpected case member")


def unpack(path, pin=None, archive_only=False):
    root=path.parent
    dest=root/"Dataset"
    check(not dest.exists() and not dest.is_symlink(), "Dataset already exists. Refusing to replace it.")
    check(path.stat().st_size==SIZE and (archive_only or shutil.disk_usage(root).free>EXPANDED+1000000000),"archive size or disk")
    with path.open("rb") as f:
        f.seek(START)
        check(hashlib.sha256(f.read()).hexdigest()==DIRECTORY_HASH,"unexpected official ZIP directory")
    archive_hash=sha(path)
    if pin:
        check(archive_hash==pin.lower(),"ZIP SHA-256 mismatch")
    print("archive SHA-256",archive_hash,flush=True)
    with zipfile.ZipFile(path) as z, tempfile.TemporaryDirectory(dir=root) as temp:
        entries=z.infolist()
        check(len(entries)==len(set(z.namelist()))==4002,"duplicate or missing member")
        check(sum(e.file_size for e in entries)==EXPANDED,"unexpected extracted size")
        for e in entries:
            safe_member(e)
        raw=z.read("Dataset/manifest.json")
        check(hashlib.sha256(raw).hexdigest()==MANIFEST_HASH,"invalid split manifest")
        manifest=json.loads(raw)
        names=set(manifest["full_train"]+manifest["full_test"])
        check(len(names)==1000 and names=={e.filename.split("/")[1] for e in entries
                                         if e.filename.endswith(".vtu")},"case list")
        if archive_only:
            check(z.testzip() is None,"CRC mismatch")
            print("archive verified, extraction disabled",flush=True)
            return
        for i,e in enumerate(entries):
            if e.is_dir():
                continue
            target=Path(temp)/e.filename
            check(target.resolve().is_relative_to(Path(temp).resolve()),"path escaped staging area")
            target.parent.mkdir(parents=True,exist_ok=True)
            with z.open(e) as src,target.open("xb") as w:
                shutil.copyfileobj(src,w,1<<20)  # ZipExtFile checks CRC at EOF.
            check(target.stat().st_size==e.file_size,"bad extracted size")
            if i%100==0:
                print("extracted",i,"/",len(entries),flush=True)
        (Path(temp)/"Dataset").rename(dest)
    print("verified",dest,flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,required=True)
    ap.add_argument("--sha256",help="Optional independent SHA-256 pin for Dataset.zip")
    ap.add_argument("--archive-only",action="store_true",help="Retain the verified 10 GB ZIP without extracting it")
    a=ap.parse_args()
    a.root.mkdir(parents=True,exist_ok=True)
    check(not (a.root/"Dataset").exists(),"Dataset already exists")
    path=a.root/"Dataset.zip"
    fetch(path,a.archive_only)
    unpack(path,a.sha256,a.archive_only)
