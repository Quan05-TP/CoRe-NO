"""Reproduce the exact long-budget script outside of the frozen package."""
from pathlib import Path
import argparse
from hashlib import sha256


def build(src):
    if sha256(src).hexdigest() != '8dd023ceaea0048a42557697201fbfe7a34519e0524a6c183d039cffd4c7ffd5':
        raise ValueError("unexpected short schedule source")
    script = src.decode().replace('STEPS = 2048','STEPS = 8192')
    script = script.replace("('AR','CY')","('AR',)")
    script = script.replace("return (*ARMS,'PanelDirect') if t=='AR' else ARMS","return ('Flow','Tether')")
    script = script.replace('"""Post-score stress test','"""Longer schedule counterpart for post-score stress test')
    body = (script.strip()+'\n').encode()
    if sha256(body).hexdigest() != 'b9e4eab45447edc464d4f5be1c0ad480cb372bb8f407b7cfc9742570bbddf4c2':
        raise ValueError("unexpected long schedule")
    return body


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    out = p.parse_args().output
    if out.resolve().parent == Path(__file__).resolve().parent:
        raise ValueError("write outside the frozen package")
    body = build(Path(__file__).with_name('wake_check.py').read_bytes())
    with out.open('xb') as stream:
        stream.write(body)
