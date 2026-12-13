"""Shared binary membership metrics."""

import numpy as np


def report(name, rows):
    y = rows.labels.to_numpy()
    pred = rows.member_probability.to_numpy() > 0.5
    tn, fp, fn, tp = np.bincount(2 * y + pred, minlength=4)

    def ratio(a, b):
        return f"{a / b:.1%}" if b else "undefined"

    print(f"{name} (n={len(y)}) | accuracy {ratio(tp + tn, len(y))} | "
          f"member precision {ratio(tp, tp + fp)} | recall {ratio(tp, tp + fn)} | "
          f"F1 {ratio(2 * tp, 2 * tp + fp + fn)}")
    print(f"TN {tn}  FP {fp}  FN {fn}  TP {tp}")
