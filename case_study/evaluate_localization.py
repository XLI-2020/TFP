"""Indoor localization on imputed Wi-Fi fingerprints (Section 5.4).

Usage: python3 case_study/evaluate_localization.py impute_detail/impu_wifi_*.csv

A kNN regressor predicts the x/y location of a fingerprint from its imputed signal strengths.
All files are evaluated on the instances they have in common and on the same random splits.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsRegressor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.data import load_wifi


def localization_error(X, Y, train, test, k):
    """Mean Euclidean distance between predicted and true locations."""
    pred = KNeighborsRegressor(n_neighbors=k).fit(X[train], Y[train]).predict(X[test])
    return np.linalg.norm(pred - Y[test], axis=1).mean()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('files', nargs='+', help='imputed streams written to impute_detail/')
    parser.add_argument('--k', type=int, default=3, help='number of neighbors')
    parser.add_argument('--splits', type=int, default=50, help='number of random 80/20 splits')
    args = parser.parse_args()

    imputed = {os.path.basename(f): pd.read_csv(f, sep='\t', header=None, index_col=0)
               for f in args.files}
    common = sorted(set.intersection(*(set(df.index) for df in imputed.values())))
    labels = load_wifi()[1][common]
    print(f'{len(common)} common instances: {common[0]}-{common[-1]}')

    n_train = int(len(common) * 0.8)
    chronological = np.arange(len(common))
    for name, df in imputed.items():
        X = df.loc[common].values
        scores = []
        for seed in range(args.splits):
            order = np.random.RandomState(seed).permutation(len(common))
            scores.append(localization_error(X, labels, order[:n_train], order[n_train:], args.k))
        last = localization_error(X, labels, chronological[:n_train], chronological[n_train:], args.k)
        print(f'{name}\n    random splits: {np.mean(scores):.2f} m (std {np.std(scores):.2f})'
              f'    train on first 80%, test on last 20%: {last:.2f} m')
