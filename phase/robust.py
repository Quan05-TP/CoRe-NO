"""Sensitivity to overfitting and a training rule penalizing error dispersion.

Always keep query input geometry, number of model calls and training cap
fixed. Each batch has 64 items from the paired training populations.
"""
import sys
from pathlib import Path
import torch
from evolve import clockfit
from . import worker


def robust(p,y):
    err=p-y
    rms=lambda u:(u.flatten(1).square().mean(1)+1.e-5).sqrt()
    # Normalize errors by the scale of the supervised source responses,
    # avoiding a preference for folds with fast, high-amplitude motion.
    d=rms(err[:,1]-err[:,0])/(.16+rms(y[:,1]-y[:,0]))
    v=rms(err)/(.3+rms(y))
    score=v+.35*d
    return score.mean()+.3*(score-score.mean()).square().mean().add(1.e-6).sqrt()


def main(public,root,slot):
    worker.CAP=6.
    clockfit._loss=robust
    clockfit._rmse=robust
    worker.work(public,root,slot,["time"],worker.ARMS)


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
