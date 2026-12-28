"""A800 development-only eight-way paired study, no held datasets."""
import sys
import random
import time
import traceback
from pathlib import Path

from .pilot import pilot
from .source import SEEDS


def main(dest, slot):
    assert 0 <= slot < 8
    import torch
    assert torch.cuda.device_count() == 1 and "A800" in torch.cuda.get_device_name()
    seed = SEEDS[slot] - 10000
    models = "Bridge BranchOnly NoModes NoProbe BlindScale EnergyBridge BridgeFlat Lift EnergyOnly NoProduct GatedOdd SingleHead Reach NoOrder Last SHRED Senseiver Position".split()
    random.Random(95542 + slot).shuffle(models)
    dest.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    for name in models:
        if (dest/f"{name}_{seed}.pt").is_file():
            continue
        try:
            print("start", name, seed, time.time(), flush=True)
            pilot([name], dest, steps=12288, seed=seed, graph=True, parts=64, n=1536, batch=128)
            print("done", name, round(time.monotonic()-started, 2), flush=True)
        except Exception:
            traceback.print_exc()
            (dest/f"{name}_{seed}.error").write_text(traceback.format_exc())
            torch.cuda.empty_cache()
    print("end", slot, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]))
