"""Score the independent spectroscopic sample after running get_image_cutout.py."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata
from torch.utils.data import DataLoader
from torchvision.models import resnet50

from classification_metrics import report
from get_image_cutout import CATALOG, OUTPUT, ROOT, valid_image
from train import Galaxies


def summarize(name, rows):
    report(name, rows)
    y = rows.labels.to_numpy()
    score = rows.member_probability.to_numpy()
    pos, neg = y.sum(), len(y) - y.sum()
    if not pos or not neg:
        return
    auc = (rankdata(score)[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg)
    # Accumulate tied probabilities together for the precision-recall curve.
    order = np.argsort(-score)
    ends = np.r_[np.diff(score[order]) != 0, True]
    tp = np.cumsum(y[order])[ends]
    precision = tp / (np.flatnonzero(ends) + 1)
    ap = np.sum(np.diff(tp, prepend=0) * precision) / pos
    print(f"ROC AUC {auc:.3f} | average precision {ap:.3f}")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, default=OUTPUT)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "Models/perseus_best.pt")
    parser.add_argument("--csv", type=Path, help="Save predictions alongside spectroscopy")
    args = parser.parse_args()
    rows = pd.read_csv(CATALOG, dtype={"objID": str, "specObjID": str},
                       usecols=["objID", "specObjID", "ra", "dec", "files", "labels",
                                "z", "zWarning", "R_mag", "g_z", "distance"])
    if not rows.objID.is_unique or not rows.files.is_unique:
        parser.error("Duplicate test objects or filenames")
    if rows.z.isna().any() or not (rows.labels == ((rows.z > .01) & (rows.z < .033))).all():
        parser.error("Test labels disagree with spectroscopic membership")
    train_ids = pd.read_csv(ROOT / "Sheets/trainObjects_filtered_CrossMatched.csv",
                            skiprows=1, dtype=str).objID
    if rows.objID.isin(train_ids).any():
        parser.error("Test objects overlap the training crossmatch")
    paths = [(args.images / name).resolve() for name in rows.files]
    missing = sum(not valid_image(path) for path in paths)
    if missing:
        parser.error(f"{missing}/{len(rows)} missing or invalid images. Run uv run src/get_image_cutout.py")

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = resnet50(weights=None, num_classes=2)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    dataset = Galaxies(list(zip(paths, rows.labels)), training=False)
    loader = DataLoader(dataset, batch_size=8)
    rows["member_probability"] = torch.cat([model(x).softmax(1)[:, 1] for x, _ in loader]).numpy()
    rows["prediction"] = (rows.member_probability > .5).astype(int)
    print(f"Checkpoint epoch {checkpoint['epoch']}")
    summarize("Independent test", rows)
    summarize("zWarning = 0", rows[rows.zWarning == 0])
    if args.csv:
        rows.to_csv(args.csv, index=False)


if __name__ == "__main__":
    main()
