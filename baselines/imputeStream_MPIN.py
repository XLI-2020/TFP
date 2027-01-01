"""MPIN: message propagation imputation network, trained on each window."""
import os
import sys

import numpy as np
import torch
from torch_geometric.nn import SAGEConv

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.models import model_size_mb
from utils.stream import make_parser, run
from utils.tfp import tng_edge_index

if __name__ == '__main__':
    parser = make_parser(__doc__)
    parser.add_argument('--tau', type=int, default=5, help='MPIN runs on the same temporal graph as wTFP')
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--out_channels', type=int, default=256)
    parser.add_argument('--lr', type=float, default=0.01)
    parser.add_argument('--weight_decay', type=float, default=0.1)
    args = parser.parse_args()

    edge_index = tng_edge_index(args.T + args.p, args.tau)

    def impute(window):
        D = window.shape[1]
        observed = torch.from_numpy(~np.isnan(window)).long()
        X = torch.from_numpy(np.nan_to_num(window)).float()
        model = torch.nn.ModuleList([SAGEConv(D, args.out_channels), SAGEConv(D, args.out_channels),
                                     torch.nn.Linear(args.out_channels, D)])
        *layers, regressor = model
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        for _ in range(args.epochs):
            optimizer.zero_grad()
            loss = 0
            imputed = X
            for layer in layers:
                pred = regressor(layer(imputed, edge_index))
                imputed = X * observed + pred * (1 - observed)
                loss = loss + torch.sum(torch.abs(X - pred) * observed) / (observed.sum() + 1e-5)
            loss.backward()
            optimizer.step()
        return imputed.detach(), model_size_mb(model)

    run('MPIN', impute, args, tag=f'_tau_{args.tau}_epoch_{args.epochs}')
