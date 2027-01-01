"""SAITS: self-attention-based imputation, trained on each window."""
import os
import sys

import torch
from pypots.imputation import SAITS

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.models import model_size_mb
from utils.stream import make_parser, run

if __name__ == '__main__':
    parser = make_parser(__doc__, T=150)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--step_len', type=int, default=5,
                        help='the window is cut into series of this length; must divide T + p')
    args = parser.parse_args()

    def impute(window):
        D = window.shape[1]
        X = torch.FloatTensor(window).view(-1, args.step_len, D)
        imputer = SAITS(n_steps=args.step_len, n_features=D, n_layers=2, d_model=256, d_inner=128,
                        n_head=4, d_k=64, d_v=64, dropout=0.1, epochs=args.epochs,
                        device=torch.device('cpu'))
        imputer.fit(X)
        return imputer.impute(X).reshape(-1, D), model_size_mb(imputer.model)

    run('SAITS', impute, args, tag=f'_epoch_{args.epochs}')
