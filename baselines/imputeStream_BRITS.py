"""BRITS: bidirectional recurrent imputation, trained on each window."""
import os
import sys

import torch
from pypots.imputation import BRITS

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.models import model_size_mb
from utils.stream import make_parser, run

if __name__ == '__main__':
    parser = make_parser(__doc__, T=150)
    parser.add_argument('--epochs', type=int, default=50)
    args = parser.parse_args()

    def impute(window):
        X = torch.FloatTensor(window).unsqueeze(0)  # the window is one series of T + p steps
        imputer = BRITS(n_steps=len(window), n_features=window.shape[1], rnn_hidden_size=64,
                        epochs=args.epochs, device=torch.device('cpu'))
        imputer.fit(X)
        return imputer.impute(X)[0], model_size_mb(imputer.model)

    run('BRITS', impute, args, tag=f'_epoch_{args.epochs}')
