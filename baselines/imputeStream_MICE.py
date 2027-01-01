"""MICE: multiple imputation by chained equations."""
import os
import sys

import numpy as np
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.stream import make_parser, run

if __name__ == '__main__':
    parser = make_parser(__doc__, T=150)
    parser.add_argument('--col_batch', type=int, default=0,
                        help='impute this many dimensions at a time, for high-dimensional data; 0 for all')
    args = parser.parse_args()

    def impute(window):
        window[:, np.isnan(window).all(axis=0)] = 0  # dimensions without any observation
        step = args.col_batch or window.shape[1]
        parts = [IterativeImputer(random_state=12).fit_transform(window[:, j:j + step])
                 for j in range(0, window.shape[1], step)]
        return np.concatenate(parts, axis=1)

    run('MICE', impute, args)
