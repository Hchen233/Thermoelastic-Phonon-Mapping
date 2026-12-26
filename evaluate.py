"""Evaluate the saved Marmousi 13-class models, with optional mismatch control."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from phonon_core.models import QResidualNet, mlp_mapper
from phonon_core.pretraining import evaluate_q, load_arrays
from phonon_core.recognition import (derangement, evaluate_mapper, fit_mapper,
                                    to_numpy, training_samples, trajectory_descriptor)

ROOT = Path(__file__).resolve().parent


def evaluate_project(model_dir=ROOT/'models/marmousi13', q_dir=ROOT/'models/phonon',
                     output=ROOT/'artifacts/evaluation', seeds=None,
                     check_phonon=False, mismatch_control=False):
    seeds = seeds or [20260927, 20260928, 20260929]
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    data = load_arrays(ROOT/'data/marmousi13.npz')
    q_data = load_arrays(ROOT/'data/q_pretraining.npz') if check_phonon else None
    results = []
    for seed in seeds:
        saved = torch.load(Path(model_dir)/f'mapper_seed_{seed}.pt', map_location='cpu', weights_only=True)
        model = mlp_mapper()
        model.load_state_dict(saved['state_dict'])
        metrics, predictions = evaluate_mapper(model, saved, data)
        row = {'seed': seed, 'classification': metrics}
        if check_phonon:
            q_saved = torch.load(Path(q_dir)/f'q_seed_{seed}.pt', map_location='cpu', weights_only=True)
            q_model = QResidualNet()
            q_model.load_state_dict(q_saved['state_dict'])
            row['phonon_reconstruction'] = evaluate_q(q_model, q_saved['config'], q_data)
        if mismatch_control:
            print(f'Seed {seed}: fitting the mismatched-supervision control', flush=True)
            curves, labels = training_samples(data, seed)
            x = trajectory_descriptor(curves, data['design_pinv'])
            xz = (x-to_numpy(saved['sx_mean']))/to_numpy(saved['sx_scale'])
            targets = (to_numpy(saved['phi'])-to_numpy(saved['sy_mean']))/to_numpy(saved['sy_scale'])
            wrong_model = fit_mapper(xz, labels, targets[derangement(seed)], seed)
            row['mismatch_control'], _ = evaluate_mapper(wrong_model, saved, data)
        results.append(row)
        np.savez_compressed(output/f'predictions_{seed}.npz', **predictions)
        print(json.dumps({'seed': seed, 'train_accuracy_percent': metrics['optimization_train']['phonon_accuracy_percent'],
                          'test_accuracy_percent': metrics['test']['phonon_accuracy_percent']}), flush=True)
    summary = {'seeds': seeds, 'n_classes': 13, 'results': results,
               'mean_classification': {split: {key: float(np.mean([r['classification'][split][key] for r in results]))
                                              for key in ['no_phonon_accuracy_percent', 'phonon_accuracy_percent', 'gain_pp']}
                                       for split in ['optimization_train', 'calibration', 'test']}}
    (output/'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    return summary


def main():
    import sys
    if '--legacy' not in sys.argv:
        from evaluate_paper import main as paper_main
        paper_main()
        return
    parser = argparse.ArgumentParser()
    parser.add_argument('--legacy', action='store_true', help='Evaluate the original benchmark, not manuscript Figure 6.')
    parser.add_argument('--model-dir', type=Path, default=ROOT/'models/marmousi13')
    parser.add_argument('--q-model-dir', type=Path, default=ROOT/'models/phonon')
    parser.add_argument('--output', type=Path, default=ROOT/'artifacts/evaluation')
    parser.add_argument('--seeds', nargs='+', type=int)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--check-phonon', action='store_true')
    parser.add_argument('--mismatch-control', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    summary = evaluate_project(args.model_dir, args.q_model_dir, args.output,
                               args.seeds, args.check_phonon, args.mismatch_control)
    print(json.dumps(summary['mean_classification'], ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
