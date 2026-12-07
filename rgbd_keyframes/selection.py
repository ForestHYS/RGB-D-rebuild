"""Uniform baseline and shared exact frame budget."""
from dataclasses import dataclass
from math import ceil
import numpy as np

@dataclass(frozen=True)
class SelectionConfig:
    budget_ratio: float = .15

def select_uniform(frames, config):
    if len(frames)<2 or not 0<config.budget_ratio<=1:
        raise ValueError('Need at least two frames and budget in (0, 1]')
    count=max(2,min(len(frames),ceil(len(frames)*config.budget_ratio)))
    return np.rint(np.linspace(0,len(frames)-1,count)).astype(int).tolist(), []
