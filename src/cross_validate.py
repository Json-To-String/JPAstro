"""Compare scratch and ImageNet ResNet50 at a fixed epoch on matched grouped folds."""

import argparse
from datetime import datetime
from pathlib import Path

import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from splits import grouped_folds
from train import ROOT, Galaxies, fit


@torch.inference_mode()
def predict(model, val):
    model.eval()
    device = next(model.parameters()).device
    loader = DataLoader(Galaxies(val, False), batch_size=8)
    return torch.cat([model(x.to(device)).softmax(1)[:, 1].cpu() for x, _ in loader]).numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--output", type=Path, default=ROOT / "results/cv" / datetime.now().strftime("%Y%m%d-%H%M%S"))
    args = parser.parse_args()
    if min(args.batch_size, args.epochs, args.lr) <= 0:
        parser.error("epochs, batch size and learning rate must be positive")
    args.smoke = False
    args.output.mkdir(parents=True, exist_ok=False)
    print(args.output)
    metrics = []
    for fold, (train, val) in enumerate(grouped_folds(ROOT / "Sheets/trainObjects_filtered.csv", args.seed), 1):
        for init in ("scratch", "imagenet"):
            args.pretrained = init == "imagenet"
            name = f"{init}-{fold}"
            print(name, flush=True)
            with SummaryWriter(str(args.output / name)) as writer:
                model = fit(args, train, val, writer, fixed_epochs=True)
                rows = pd.DataFrame(val, columns=["files", "labels"])
                rows["member_probability"] = predict(model, val)
                del model
            rows.to_csv(args.output / f"{name}.csv", index=False)
            score = rows.member_probability
            metrics.append(dict(fold=fold, init=init, epochs=args.epochs, seed=args.seed,
                                lr=args.lr, batch_size=args.batch_size,
                                accuracy=accuracy_score(rows.labels, score > .5),
                                f1=f1_score(rows.labels, score > .5),
                                auc=roc_auc_score(rows.labels, score)))
            pd.DataFrame(metrics).to_csv(args.output / "metrics.csv", index=False)
    print(pd.DataFrame(metrics).groupby("init")[["accuracy", "f1", "auc"]].agg(["mean", "std"]))


if __name__ == "__main__":
    main()
