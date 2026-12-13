"""Keep objects within one arcsecond together, including transitive matches."""

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import StratifiedGroupKFold


def sky_vectors(rows):
    ra, dec = np.deg2rad(rows[["ra", "dec"]].to_numpy()).T
    return np.column_stack((np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)))


def grouped_folds(path, seed):
    rows = pd.read_csv(path)
    tree = cKDTree(sky_vectors(rows))
    radius = 2 * np.sin(np.deg2rad(1 / 3600) / 2)
    graph = tree.sparse_distance_matrix(tree, radius, output_type="coo_matrix")
    _, groups = connected_components(graph, directed=False)
    splitter = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
    samples = list(zip(rows.files, rows.labels))
    for train, val in splitter.split(rows, rows.labels, groups):
        yield [samples[i] for i in train], [samples[i] for i in val]
