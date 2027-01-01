"""wTFP: window-based temporal feature propagation with a fixed tau (Algorithm 2)."""
import numpy as np
import torch

from utils.stream import make_parser, run
from utils.tfp import knn_edge_index, propagate, radius_edge_index, tng_edge_index

if __name__ == '__main__':
    parser = make_parser(__doc__)
    parser.add_argument('--tau', type=int, default=5, help='retrospect length')
    parser.add_argument('--epochs', type=int, default=100, help='number of propagation iterations L')
    parser.add_argument('--graph', choices=['tng', 'knn', 'radius'], default='tng',
                        help='graph type; knn and radius are the alternatives of Section 5.3.1')
    parser.add_argument('--k', type=int, default=10, help='neighbors per instance for --graph knn')
    parser.add_argument('--r', type=float, default=3.0, help='distance threshold for --graph radius')
    args = parser.parse_args()

    # Property 2: the adjacency matrix is the same for every window, so compute it once
    tng = tng_edge_index(args.T + args.p, args.tau)

    def impute(window):
        missing = torch.from_numpy(np.isnan(window))
        X = torch.from_numpy(np.nan_to_num(window)).float()
        if args.graph == 'tng':
            edge_index = tng
        elif args.graph == 'knn':
            edge_index = knn_edge_index(X, args.k)
        else:
            edge_index = radius_edge_index(X, args.r)
        return propagate(X, missing, edge_index, args.epochs)

    method, param = {'tng': ('wTFP', f'tau_{args.tau}'),
                     'knn': ('wTFP-knn', f'k_{args.k}'),
                     'radius': ('wTFP-radius', f'r_{args.r}')}[args.graph]
    run(method, impute, args, tag=f'_{param}_epoch_{args.epochs}')
