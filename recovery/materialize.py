"""Reconstruct the immutable Atlas inputs from the public checkout, preserving byte pins."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import tempfile

HERE = Path(__file__).resolve().parent
BRIDGE = 'c1487e4e772fb96e08a26066a5c7546b9fb2da5393d9e76153d207d6b24fa669'
INTERLEAVED = '2afd843393b57134d62ab8e8643e9eb12040b703e668d37070b05cc6f82af238'
REVIEW = '212244c57752f7528c97ea495811adc0af9de68625cbf1fc2a699fc72b159525'
MIGRATE = 'c27a1429b5355748deafb1c451f1d4c7a18c22280bc7629dc80ad165da26bd24'


def locked_bytes(path, digest):
    original = path.read_bytes()
    lf = original.replace(b'\r\n', b'\n')
    crlf = lf.replace(b'\n', b'\r\n')
    # Two of the Python sources originally used LF on the last line alone.
    for candidate in (original, lf, crlf, crlf[:-2]+b'\n' if crlf.endswith(b'\r\n') else crlf):
        if sha256(candidate).hexdigest() == digest:
            return candidate
    raise ValueError(f'Unexpected source bytes for {path.name}')


def build(destination):
    root = HERE.parent
    pins = json.loads((HERE/'prior.json').read_bytes())
    files = {}
    for path, digest in pins.items():
        rel = Path(path)
        if (rel.is_absolute() or '..' in rel.parts or rel.parts[0] not in ('atlas','zero423')
                or rel.suffix != '.py' and path != 'atlas/matrix.csv'):
            raise ValueError('invalid pinned path')
        files[Path('src_stable')/rel] = locked_bytes(root/rel, digest)
    data = locked_bytes(root/'atlas/bridge_lanes.py', BRIDGE)
    old = b'expanded = local+list(range(4,4+len(local)))'
    new = b'expanded = [r for i,rank in enumerate(local) for r in (rank,4+i)]'
    bridge = data.replace(old, new)
    if sha256(bridge).hexdigest() != INTERLEAVED:
        raise ValueError('unexpected interleaved launcher')
    files.update({'bridge_gg.py':bridge,
                  'mechanism_review.py':locked_bytes(root/'atlas/mechanism_review.py',REVIEW),
                  'atlas_recover_advice.py':locked_bytes(HERE/'atlas_recover_advice.py',MIGRATE)})
    destination = destination.resolve()
    if destination.exists():
        raise FileExistsError(destination)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp)/'stage'
        for name, value in files.items():
            path = stage/name
            path.parent.mkdir(exist_ok=True,parents=True)
            path.write_bytes(value)
        stage.rename(destination)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('destination', type=Path)
    build(p.parse_args().destination)
