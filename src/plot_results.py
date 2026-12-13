"""Build a Perseus classification report from a checkpoint or its exported predictions."""

import argparse
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             precision_recall_curve, roc_auc_score, roc_curve)

from get_image_cutout import CATALOG, OUTPUT, ROOT

INK, TEAL, GOLD, GRAY = "#162d48", "#007c78", "#c65b29", "#65778b"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#afbdcb", "text.color": INK,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "axes.titleweight": "bold", "axes.titlepad": 12, "font.size": 10})


def metrics(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(tn=tn, fp=fp, fn=fn, tp=tp, accuracy=(tn + tp) / len(y),
                purity=tp / (tp + fp) if tp + fp else np.nan,
                completeness=tp / (tp + fn) if tp + fn else np.nan,
                f1=2 * tp / (2 * tp + fp + fn) if tp + fp + fn else np.nan)


def operating_point(validation):
    clean = validation[validation.nearest_train_arcsec > 1]
    if clean.labels.nunique() != 2:
        raise ValueError("Both classes are required for threshold selection")
    p, r, t = precision_recall_curve(clean.labels, clean.member_probability)
    f = 2 * p * r / np.maximum(p + r, 1e-12)
    return t[np.argmax(f[:-1])], len(clean)


def page(title, subtitle, rows=2, cols=2):
    fig, axes = plt.subplots(rows, cols, figsize=(12, 9), squeeze=False)
    fig.subplots_adjust(left=.115, right=.96, bottom=.09, top=.82, hspace=.5, wspace=.29)
    fig.text(.06, .93, title, size=22, weight="bold")
    fig.text(.06, .886, subtitle, color=GRAY, size=12)
    return fig, axes.flat


def save(fig, pdf, path):
    fig.savefig(path, dpi=160)
    pdf.savefig(fig)
    plt.close(fig)


def matrix(ax, y, pred, title):
    m = confusion_matrix(y, pred, labels=[0, 1])
    frac = m / m.sum(1, keepdims=True)
    ax.imshow(frac, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i, j in np.ndindex(2, 2):
        ax.text(j, i, f"{m[i,j]}\n{frac[i,j]:.1%}", ha="center", va="center",
                size=15, color="white" if frac[i,j] > .55 else INK)
    names = ["Nonmember", "Member"]
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=names, yticklabels=names,
           xlabel="Predicted class", ylabel="Spectroscopic class", title=title)


def overview(data, threshold, n):
    y, s = data.labels, data.member_probability
    fig, ax = page("Perseus cluster membership",
                   f"{len(y)} independent spectra   /   {sum(y)} members   /   "
                   f"Second cutoff maximizes F1 on {n} validation objects")
    fpr, tpr, _ = roc_curve(y, s)
    p, r, _ = precision_recall_curve(y, s)
    ax[0].plot([0, 1], [0, 1], "--", color=GRAY)
    ax[0].plot(fpr, tpr, lw=2.5, color=TEAL)
    ax[0].set(title=f"ROC   ·   AUC {roc_auc_score(y,s):.3f}",
              xlabel="False positive rate", ylabel="True positive rate")
    ax[1].axhline(y.mean(), ls="--", color=GRAY)
    ax[1].step(r, p, where="post", lw=2.5, color=TEAL)
    ax[1].set(title=f"Precision–recall   ·   AP {average_precision_score(y,s):.3f}",
              xlabel="Completeness (recall)", ylabel="Purity (precision)")
    for a in (ax[0], ax[1]):
        a.set(xlim=(-.02, 1.02), ylim=(-.02, 1.04))
        a.grid(alpha=.16)
    for i, (pred, title, color) in enumerate([(s > .5, "Default > 0.500", INK),
                                             (s >= threshold, f"Validation ≥ {threshold:.3f}", GOLD)]):
        m = metrics(y, pred)
        matrix(ax[i+2], y, pred, f"{title}   ·   F1 {m['f1']:.3f}")
        ax[0].scatter(m["fp"] / (m["fp"] + m["tn"]), m["completeness"], c=color, zorder=4)
        ax[1].scatter(m["completeness"], m["purity"], c=color, label=title, zorder=4)
    ax[1].legend(frameon=False, loc="lower left")
    return fig


def trends(data, out):
    fig, axes = page("Where does classification change?",
                     "Default cutoff   /   Quintiles labeled by median and member count   /   Gaps indicate undefined rates")
    records = []
    for a, (field, title) in zip(axes, [("R_mag", "Apparent r magnitude"),
                                        ("g_z", "g − z color (mag)"), ("z", "Spectroscopic redshift"),
                                        ("distance", "Cluster-centric radius (arcmin)")]):
        bins = pd.qcut(data[field], 5, duplicates="drop")
        stats = []
        for _, group in data.groupby(bins, observed=True):
            stats.append(dict(field=field, low=group[field].min(), high=group[field].max(),
                              median=group[field].median(), n=len(group),
                              **metrics(group.labels, group.prediction)))
        records.extend(stats)
        for key, color in [("accuracy", INK), ("purity", TEAL), ("completeness", GOLD)]:
            a.plot([x[key] for x in stats], "o-", color=color, label=key.capitalize(), lw=2)
        a.set_xticks(range(len(stats)), [f"{x['median']:.3g}\n{x['tp']+x['fn']}/{x['n']}" for x in stats])
        a.set(title=title, ylim=(-.04, 1.05))
        a.yaxis.set_major_formatter(PercentFormatter(1))
        a.grid(axis="y", alpha=.22)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    pd.DataFrame(records).to_csv(out / "bins.csv", index=False)
    return fig


def galleries(data, images, out, pdf):
    errors = data[data.prediction != data.labels].copy()
    errors["error"] = np.where(errors.labels == 0, "False positive", "False negative")
    errors["confidence"] = abs(errors.member_probability - .5)
    errors = errors.sort_values(["error", "confidence"], ascending=False)
    errors.to_csv(out / "errors.csv", index=False)
    for kind, rows in errors.groupby("error", sort=False):
        for start in range(0, len(rows), 20):
            fig, axes = page(f"{kind}s   /   {len(rows)} total",
                             "Sorted by confidence at the default cutoff   /   Object ID, member probability and redshift", 4, 5)
            fig.subplots_adjust(left=.03, right=.97, top=.845, bottom=.07, hspace=.55, wspace=.12)
            for a in axes:
                a.axis("off")
            for a, row in zip(axes[:], rows.iloc[start:start+20].itertuples()):
                with Image.open(images / row.files) as image:
                    a.imshow(np.asarray(image))
                a.text(.5, -.06, f"{row.objID}\nP {row.member_probability:.3f}    z {row.z:.4f}",
                       transform=a.transAxes, va="top", ha="center", size=8)
            save(fig, pdf, out / f"{kind.lower().replace(' ', '_')}_{start//20+1}.png")


def compare(data, threshold, out):
    legacy = pd.read_csv(CATALOG, dtype={"objID": str}).set_index("objID").loc[data.objID]
    if not np.array_equal(legacy.labels, data.labels) or not legacy.pred_labels.isin([0, 1]).all():
        raise ValueError("Historical labels do not match independent catalog")
    data["tensorflow"] = legacy.pred_labels.to_numpy()
    data["selected"] = (data.member_probability >= threshold).astype(int)
    results = []
    for sample, rows in [("All", data), ("zWarning = 0", data[data.zWarning == 0])]:
        for key, name, cut in [("tensorflow", "TensorFlow archive", None),
                               ("prediction", "PyTorch default", .5),
                               ("selected", "PyTorch validation", threshold)]:
            results.append(dict(sample=sample, model=name, threshold=cut, n=len(rows),
                                **metrics(rows.labels, rows[key])))
    table = pd.DataFrame(results)
    print(table.to_string(index=False))
    table.to_csv(out / "comparison.csv", index=False)
    data.to_csv(out / "predictions.csv", index=False)
    fig, axes = page("Historical model comparison",
                     "Archived TensorFlow classifications matched by SDSS object ID   /   Both PyTorch cutoffs use the same checkpoint", 2, 1)
    for a, (name, group) in zip(axes, table.groupby("sample", sort=False)):
        for i, (_, row) in enumerate(group.iterrows()):
            x = np.arange(4) + (i - 1) * .25
            bars = a.bar(x, row[["accuracy", "purity", "completeness", "f1"]].astype(float),
                         width=.23, color=[GRAY, TEAL, GOLD][i], label=row.model)
            a.bar_label(bars, fmt=lambda v: f"{v:.1%}", padding=3)
        a.set_xticks(range(4), ["Accuracy", "Purity", "Completeness", "F1"])
        a.set(ylim=(0, 1.06), title=f"{name}   ·   {group.n.iloc[0]} spectra")
        a.yaxis.set_major_formatter(PercentFormatter(1))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    return fig


def fold_comparison(path):
    scores = pd.read_csv(path)
    if scores.epochs.nunique() != 1 or scores.seed.nunique() != 1:
        raise ValueError("Expected one matched cross-validation experiment")
    fig, axes = page("Grouped five-fold cross-validation",
                     f"Training catalog only   /   {scores.epochs.iloc[0]} epoch(s) per fold   /   "
                     f"Seed {scores.seed.iloc[0]}   /   Dashed lines show fold means", 1, 3)
    fig.subplots_adjust(top=.73, bottom=.22)
    for a, key in zip(axes, ["accuracy", "f1", "auc"]):
        paired = scores.pivot(index="fold", columns="init", values=key)
        if set(paired.index) != set(range(1, 6)) or paired.isna().any().any():
            raise ValueError("Incomplete five-fold comparison")
        for init, color in [("scratch", GOLD), ("imagenet", TEAL)]:
            values = paired[init]
            a.plot(values.index, values, "o-", color=color, lw=2, label=init.capitalize())
            a.axhline(values.mean(), color=color, ls="--")
        a.set(xticks=range(1, 6), xlabel="Fold", title=key.upper(), ylim=(0, 1.03))
        a.grid(axis="y", alpha=.22)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center",
               bbox_to_anchor=(.5, .08), ncol=2, frameon=False)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/report")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "Models/perseus_best.pt")
    parser.add_argument("--images", type=Path, default=OUTPUT)
    parser.add_argument("--cv", type=Path, help="Optional metrics.csv from cross_validate.py")
    parser.add_argument("--reuse", action="store_true", help="Read validation.csv and independent.csv already in output")
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    if not args.reuse:
        for script, filename, extra in [("validate", "validation", []),
                                        ("evaluate_independent", "independent", ["--images", str(args.images)])]:
            subprocess.run([sys.executable, str(ROOT / f"src/{script}.py"), "--checkpoint",
                            str(args.checkpoint), "--csv", str(out / f"{filename}.csv"), *extra], check=True)
    threshold, n = operating_point(pd.read_csv(out / "validation.csv"))
    data = pd.read_csv(out / "independent.csv", dtype={"objID": str, "specObjID": str})
    with PdfPages(out / "report.pdf") as pdf:
        save(overview(data, threshold, n), pdf, out / "overview.png")
        save(compare(data, threshold, out), pdf, out / "comparison.png")
        save(trends(data, out), pdf, out / "trends.png")
        if args.cv:
            save(fold_comparison(args.cv), pdf, out / "folds.png")
        galleries(data, args.images, out, pdf)
    print(out / "report.pdf")


if __name__ == "__main__":
    main()
