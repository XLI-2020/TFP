"""Datasets, and the artificial removal of values used for evaluation."""
import os

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# dataset name in the paper -> file in Datasets/
FILES = {
    'motion': 'motion_normal.txt',
    'water': 'bafu_normal.txt',
    'gas': 'drift6_normal.txt',
}
# Wi-Fi fingerprints of the case study (Section 5.4); not shipped with the repository
WIFI_FILE = 'fp_sample_KDM.csv'


def load_wifi():
    """Time-ordered Wi-Fi fingerprints (standardized) and their x/y locations."""
    path = os.path.join(ROOT, 'Datasets', WIFI_FILE)
    df = pd.read_csv(path, index_col=0).sort_values(by='ts').reset_index(drop=True)
    features = df.iloc[:, :-4].values  # the last four columns are floor, x, y, ts
    return StandardScaler().fit_transform(features).round(4), df[['x', 'y']].values


def load_dataset(name, length):
    """The first `length` instances of a dataset, as an n x D array."""
    name = name.lower()
    if name == 'wifi':
        return load_wifi()[0][:length]
    path = os.path.join(ROOT, 'Datasets', FILES[name])
    return pd.read_csv(path, sep=' ', header=None).values[:length]


def remove_values(X, ratio, block_len=0):
    """Replace a random fraction of the observed values by NaN.

    With block_len > 0, additionally remove one block of that many consecutive
    instances at a random position in every dimension.
    """
    rng = np.random.RandomState(2025)
    flat = X.flatten()
    observed = np.where(~np.isnan(flat))[0]
    flat[rng.choice(observed, int(len(observed) * ratio), replace=False)] = np.nan
    X = flat.reshape(X.shape)
    if block_len > 0:
        for d in range(X.shape[1]):
            start = rng.randint(0, len(X) - block_len + 1)
            X[start:start + block_len, d] = np.nan
    return X


def add_stream_args(parser):
    parser.add_argument('--dataset', type=str.lower, default='motion', choices=[*FILES, 'wifi'])
    parser.add_argument('--miss_ratio', type=float, default=0.5,
                        help='fraction of observed values to remove')
    parser.add_argument('--block_len', type=int, default=0,
                        help='length of the missing block per dimension; 0 for none')
    parser.add_argument('--sequence_len', type=int, default=600,
                        help='number of instances to stream')


def make_messages(args):
    """Yield the stream described by add_stream_args, one dict per instance."""
    truth = load_dataset(args.dataset, args.sequence_len)
    test = remove_values(truth, args.miss_ratio, args.block_len)
    for i in range(len(truth)):
        message = {'index': i, 'test': test[i].tolist(), 'truth': truth[i].tolist()}
        if i == 0:
            message['meta_info'] = {'miss_ratio': args.miss_ratio, 'seq_len': args.sequence_len,
                                    'dataset': args.dataset, 'block_len': args.block_len}
        yield message
