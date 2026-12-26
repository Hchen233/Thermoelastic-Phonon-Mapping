"""Train the manuscript class-deranged control, preserving the original decoding dictionary."""
import argparse
from pathlib import Path
import numpy as np
import torch
from phonon_core.recognition import training_samples, trajectory_descriptor, to_numpy, derangement, fit_mapper

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', type=Path, default=ROOT/'artifacts/retrained_marmousi13')
    args = parser.parse_args()
    torch.set_num_threads(4)
    saved = torch.load(args.model_dir/'mapper_seed_20260928.pt', map_location='cpu', weights_only=True)
    with np.load(ROOT/'data/marmousi13_continuous.npz', allow_pickle=False) as f:
        data = dict(f)
    curves, labels = training_samples(data, 20260928)
    desc = trajectory_descriptor(curves, data['design_pinv'])
    x = (desc-to_numpy(saved['sx_mean']))/to_numpy(saved['sx_scale'])
    phi = (to_numpy(saved['phi'])-to_numpy(saved['sy_mean']))/to_numpy(saved['sy_scale'])
    permutation = derangement(20260928)
    model = fit_mapper(x, labels, phi[permutation], 20260928)
    checkpoint = dict(saved)
    checkpoint['state_dict'] = model.state_dict()
    checkpoint['supervision_permutation'] = torch.from_numpy(permutation)
    torch.save(checkpoint, args.model_dir/'mismatched_mapper_seed_20260928.pt')


if __name__ == '__main__':
    main()
