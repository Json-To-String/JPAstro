"""Compare standalone training runs at their lowest validation loss."""

import json
from pathlib import Path

import pandas as pd


def compare(root):
    rows = [dict(run=path.parent.name, **json.loads(path.read_text()))
            for path in sorted(root.glob("*/best.json"))]
    if not rows:
        return "No saved runs found."
    return pd.DataFrame(rows).sort_values(["seed", "val_loss"]).to_string(index=False)


if __name__ == "__main__":
    print(compare(Path(__file__).resolve().parents[1] / "results/runs"))
