"""MEAN: fills missing values with the window mean of their dimension."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.stream import make_parser, run

if __name__ == '__main__':
    args = make_parser(__doc__).parse_args()

    def impute(window):
        # missing values count as 0 in the mean
        mean = np.nan_to_num(window).mean(axis=0)
        return np.where(np.isnan(window), mean, window)

    run('MEAN', impute, args)
