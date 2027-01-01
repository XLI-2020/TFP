"""MF: matrix factorization."""
import os
import sys

import numpy as np
from fancyimpute import MatrixFactorization

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.stream import make_parser, run

if __name__ == '__main__':
    args = make_parser(__doc__, T=150).parse_args()

    def impute(window):
        window[:, np.isnan(window).all(axis=0)] = 0  # dimensions without any observation
        return MatrixFactorization(verbose=False).fit_transform(window)

    run('MF', impute, args)
