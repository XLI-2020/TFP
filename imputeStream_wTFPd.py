"""wTFPd: wTFP with a retrospect length tau that follows the window sparsity (Algorithm 3)."""
import numpy as np
import torch

from utils.stream import make_parser, run
from utils.tfp import dynamic_tau, propagate, tng_edge_index, window_sparsity

if __name__ == '__main__':
    parser = make_parser(__doc__)
    parser.add_argument('--k', type=int, default=5, help='tau at window sparsity 1 (Equation 15)')
    parser.add_argument('--epochs', type=int, default=100, help='number of propagation iterations L')
    args = parser.parse_args()

    current_tau, edge_index = None, None

    def impute(window):
        global current_tau, edge_index
        missing = np.isnan(window)
        r_w = window_sparsity(missing)
        if r_w == 0:
            return window
        tau = dynamic_tau(r_w, args.k)
        if tau != current_tau:  # otherwise reuse the current adjacency matrix
            current_tau, edge_index = tau, tng_edge_index(len(window), tau)
        X = torch.from_numpy(np.nan_to_num(window)).float()
        return propagate(X, torch.from_numpy(missing), edge_index, args.epochs)

    run('wTFPd', impute, args, tag=f'_k_{args.k}_epoch_{args.epochs}')
