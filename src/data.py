from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import config

CHANNELS = ["voltage", "current", "temperature"]


def load_cell(path):
    path = Path(path)
    df = pd.read_csv(path)
    required = ["cycle", "time", *CHANNELS]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{path.name}: missing columns {missing}")
    if df[required].isna().any().any():
        raise ValueError(f"{path.name}: empty values in {required}")

    df = df.sort_values(["cycle", "time"], kind="stable")
    cycles, signals = [], []
    for cycle, g in df.groupby("cycle", sort=True):
        cycles.append(int(cycle))
        signals.append(g[CHANNELS].to_numpy(np.float32))

    cycles = np.array(cycles)
    if len(cycles) > 1 and (np.diff(cycles) != 1).any():
        raise ValueError(f"{path.name}: cycle numbers must be consecutive")

    return {"name": path.stem, "cycles": cycles, "signals": signals}


def build_inputs(signals):
    x_raw = np.zeros((len(signals), config.MAX_TIMESTEPS, config.N_TS_CHANNELS), dtype=np.float32)
    for i, s in enumerate(signals):
        s = s[:config.MAX_TIMESTEPS]
        # long cycles lose their tail, and the fourth channel must stay zero for these weights
        x_raw[i, :len(s), :3] = s

    current = np.array([s[:, 1].mean() for s in signals])
    span = current.max() - current.min()
    x_summary = np.zeros((len(signals), config.N_SUMMARY), dtype=np.float32)
    x_summary[:, 1] = (current - current.min()) / (span if span > 0 else 1.0)
    return torch.from_numpy(x_raw), torch.from_numpy(x_summary)
