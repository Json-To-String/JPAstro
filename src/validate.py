"""Evaluate the saved Perseus checkpoint on its original and filtered validation sets."""

import argparse

import numpy as np
import pandas as pd
import torch
from scipy.spatial import cKDTree
from torch.utils.data import DataLoader
from torchvision.models import resnet50

from classification_metrics import report
from splits import sky_vectors
from train import ROOT, Galaxies


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=ROOT / "Models/perseus_best.pt")
    parser.add_argument("--csv", help="Optional per-image prediction output")
    args = parser.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    catalog = pd.read_csv(ROOT / "Sheets/trainObjects_filtered.csv")
    mask = catalog.files.isin(checkpoint["validation_files"])
    val = catalog[mask].copy()
    if len(val) != len(checkpoint["validation_files"]) or not catalog.files.is_unique:
        raise ValueError("Catalog does not match checkpoint validation files")
    tree = cKDTree(sky_vectors(catalog[~mask]))
    distance, _ = tree.query(sky_vectors(val))
    val["nearest_train_arcsec"] = 3600 * np.rad2deg(2 * np.arcsin(distance / 2))

    model = resnet50(weights=None, num_classes=2)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    samples = list(zip(val.files, val.labels))
    loader = DataLoader(Galaxies(samples, training=False), batch_size=8)
    val["member_probability"] = torch.cat([model(x).softmax(1)[:, 1] for x, _ in loader]).numpy()
    print(f"Checkpoint epoch {checkpoint['epoch']}")
    report("Validation", val)
    report("Validation excluding matches within 1 arcsec", val[val.nearest_train_arcsec > 1])
    if args.csv:
        val.to_csv(args.csv, index=False)


if __name__ == "__main__":
    main()
