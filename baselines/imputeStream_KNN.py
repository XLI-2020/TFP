"""KNN: fills missing values with the mean of the K nearest instances in the window."""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.stream import make_parser, run
from utils.tfp import knn_edge_index, propagate

if __name__ == '__main__':
    parser = make_parser(__doc__)
    parser.add_argument('--k', type=int, default=10)
    args = parser.parse_args()

    def impute(window):
        missing = torch.from_numpy(np.isnan(window))
        X = torch.from_numpy(np.nan_to_num(window)).float()
        # one propagation step averages the K neighbors; missing values count as 0
        return propagate(X, missing, knn_edge_index(X, args.k), iterations=1)

    run('KNN', impute, args, tag=f'_k_{args.k}')
