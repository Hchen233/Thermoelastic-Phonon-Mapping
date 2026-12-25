"""Train the q-residual network using the bundled material-disjoint dataset."""
import argparse
import json
from pathlib import Path

import torch

from phonon_core.pretraining import load_arrays, train_q

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', choices=['cpu', 'cuda', 'auto'], default='auto')
    parser.add_argument('--seeds', nargs='+', type=int, default=[20260927, 20260928, 20260929])
    parser.add_argument('--output', type=Path, default=ROOT/'artifacts/retrained_phonon')
    args = parser.parse_args()
    device = ('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable. Use --device cpu.')
    cfg = json.loads((ROOT/'configs/phonon.json').read_text(encoding='utf-8'))
    torch.set_num_threads(cfg['threads'])
    torch.use_deterministic_algorithms(True)
    if device == 'cuda':
        import os
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    data = load_arrays(ROOT/'data/q_pretraining.npz')
    for seed in args.seeds:
        train_q(cfg, data, seed, device, args.output)


if __name__ == '__main__':
    main()
