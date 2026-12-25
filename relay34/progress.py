"""Paired step comparison within a single optimizer trajectory.

The legacy index sampler generates each stream in sequence. Changing
the maximum step count at the same seed need not preserve a prefix.
Take an extra copy of the moving average on a long trajectory. No
extra sampling, optimizer advance or target-dependent stopping.
"""
from contextlib import contextmanager
from escape30 import budget


@contextmanager
def capture(at):
    saved={}
    if not at:
        yield saved
        return
    # Called in a standalone single-process training worker only.
    original=budget.Trajectory
    class Recorder(original):
        def update(self,n):
            super().update(n)
            if n in at:
                assert n not in saved
                state={k:v.detach().clone()for k,v in self.state.items()}
                self.copy(state)
                saved[n]=state
    budget.Trajectory=Recorder
    try:
        yield saved
    finally:
        budget.Trajectory=original
    assert set(saved)==set(at)


def train(fn,k,bank,seed,**opts):
    n=opts.get("steps",8192)
    at=(8192,16384)if n>=24576 else ()
    with capture(at)as saved:
        model,meta,states=fn(k,bank,seed,**opts)
    for j,s in saved.items():
        key="step"+str(j)
        meta["used"][key]=next(r for r in meta["history"]if r[0]==j)
        states[key]=s
    return model,meta,states
