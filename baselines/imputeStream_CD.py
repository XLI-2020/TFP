"""CD: centroid decomposition."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.cd_recovery import centroid_recovery
from utils.stream import make_parser, run

if __name__ == '__main__':
    parser = make_parser(__doc__, T=150)
    parser.add_argument('--truncation', type=int, default=3,
                        help='truncation rank; 1 was used for missing ratio 0.9')
    args = parser.parse_args()

    def impute(window):
        return centroid_recovery(window, truncation=args.truncation)

    run('CD', impute, args)
