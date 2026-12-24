import argparse
import gzip
import io
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src import config
from src.data import build_inputs, load_cell
from src.model import BatteryWorldModel

ROOT = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=ROOT / "weights" / "lfp.pt.gz")
    p.add_argument("--data", default=ROOT / "sample" / "cell.csv", help="CSV of one cell")
    p.add_argument("--out", default="result", help="output name for the .csv and .png")
    args = p.parse_args()
    if Path(f"{args.out}.csv").resolve() == Path(args.data).resolve():
        p.error("--out would overwrite the input file")

    model = BatteryWorldModel()
    raw = Path(args.model).read_bytes()
    if str(args.model).endswith(".gz"):
        raw = gzip.decompress(raw)
    model.load_state_dict(torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True))
    model.eval()

    # units are not checked, time is minutes, current is C rate not amps and positive on charge, temperature is celsius
    cell = load_cell(args.data)
    signals, cycles = cell["signals"], cell["cycles"]
    if len(signals) < config.WINDOW_SIZE:
        p.error(f"at least {config.WINDOW_SIZE} consecutive cycles are needed")

    x_raw, x_summary = build_inputs(signals)
    health = []
    with torch.no_grad():
        for end in range(config.WINDOW_SIZE, len(signals) + 1):
            window = slice(end - config.WINDOW_SIZE, end)
            out = model(x_raw[window][None], x_summary[window][None])
            health.append(out["y_current"].item())
    seen = cycles[config.WINDOW_SIZE - 1:]
    ahead = cycles[-1] + np.arange(1, config.PRED_HORIZON + 1)
    forecast = out["y_future"][0].numpy()

    pd.DataFrame({
        "cycle": np.concatenate([seen, ahead]),
        "soh": np.concatenate([health, forecast]).round(4),
        "type": ["estimate"] * len(seen) + ["forecast"] * len(ahead),
    }).to_csv(f"{args.out}.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(seen, health, label="Estimate", marker="o" if len(seen) == 1 else None)
    ax.plot(ahead, forecast, "--", label="Forecast (experimental)")
    ax.set(xlabel="Cycle", ylabel="State of health", title=cell["name"])
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{args.out}.png", dpi=150)

    print(f"cycle {cycles[-1]}: state of health {health[-1]:.1%}")
    print(f"cycle {ahead[-1]}: forecast {forecast[-1]:.1%}")
    print(f"saved {args.out}.csv and {args.out}.png")


if __name__ == "__main__":
    main()
