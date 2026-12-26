"""Evaluate manuscript Figure 6 using frozen models and continuous_strata_v1."""
import json
from pathlib import Path

import numpy as np
import torch

from phonon_core.models import mlp_mapper
from phonon_core.recognition import trajectory_descriptor, pt_distance, phonon_distance

ROOT = Path(__file__).resolve().parent


def evaluate_paper(output=None, model_dir=ROOT/'models/paper'):
    with np.load(ROOT/'data/marmousi13_continuous.npz', allow_pickle=False) as source:
        data = dict(source)
    saved = torch.load(Path(model_dir)/'mapper_seed_20260928.pt',
                       map_location='cpu', weights_only=True)
    wrong = torch.load(Path(model_dir)/'mismatched_mapper_seed_20260928.pt',
                       map_location='cpu', weights_only=True)
    model = mlp_mapper().eval()
    model.load_state_dict(saved['state_dict'])
    wrong_model = mlp_mapper().eval()
    wrong_model.load_state_dict(wrong['state_dict'])
    test = data['test_mask']
    assert not np.any(test & data['calibration_mask'])
    desc = trajectory_descriptor(data['section_curves'][test], data['design_pinv'])
    truth = data['section_labels'][test]
    dx = pt_distance(data, desc, saved['dynamic_weight'])
    scores = {
        'no_phonon': dx,
        'correct_phonon': dx + saved['output_weight']*phonon_distance(model, saved, desc),
        'mismatched_phonon': dx + saved['output_weight']*phonon_distance(wrong_model, saved, desc),
    }
    metrics = {}
    predictions = {}
    for name, score in scores.items():
        predictions[name] = score.argmin(1)
        correct = int((predictions[name] == truth).sum())
        metrics[name] = dict(n_pixels=len(truth), n_correct=correct,
                             accuracy_percent=100*correct/len(truth))
    report = dict(benchmark_version='continuous_strata_v1', seed=20260928,
                  observation_seed=20261008, dynamic_weight=float(saved['dynamic_weight']),
                  output_weight=float(saved['output_weight']), spatial_cleanup=False,
                  mismatch_protocol='Class derangement; original prototypes and matched-model fusion weight.',
                  supervision_permutation=np.asarray(wrong['supervision_permutation']).tolist(),
                  pixel_metrics=metrics)
    if output is not None:
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        (output/'paper_results.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
        np.savez_compressed(output/'paper_predictions.npz', labels=truth, **predictions)
    return report


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'artifacts/paper_evaluation')
    parser.add_argument('--model-dir', type=Path, default=ROOT/'models/paper')
    args = parser.parse_args()
    torch.set_num_threads(4)
    print(json.dumps(evaluate_paper(args.output, args.model_dir), indent=2))


if __name__ == '__main__':
    main()
