"""Train the 13-class mapper; select fusion weights on calibration pixels only."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from phonon_core.models import QResidualNet
from phonon_core.pretraining import load_arrays
from phonon_core.representation import build_representation
from phonon_core.recognition import (accuracy, evaluate_mapper, fit_mapper, mapper_checkpoint,
                                    predict, pt_distance, scaler_parameters,
                                    training_samples, trajectory_descriptor)

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seeds', nargs='+', type=int, default=[20260928])
    parser.add_argument('--data', type=Path, default=ROOT/'data/marmousi13_continuous.npz')
    parser.add_argument('--q-model-dir', type=Path, default=ROOT/'models/phonon')
    parser.add_argument('--output', type=Path, default=ROOT/'artifacts/retrained_marmousi13')
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    args.output.mkdir(parents=True, exist_ok=True)
    data = load_arrays(args.data)
    q_data = load_arrays(ROOT/'data/q_pretraining.npz')
    q_targets = load_arrays(ROOT/'data/phonon_targets13.npz')['curves_cm1']
    cfg = json.loads((ROOT/'configs/marmousi13.json').read_text(encoding='utf-8'))
    for seed in args.seeds:
        print(f'Seed {seed}: constructing frozen phonon targets', flush=True)
        saved_q = torch.load(args.q_model_dir/f'q_seed_{seed}.pt', map_location='cpu', weights_only=True)
        q_model = QResidualNet()
        q_model.load_state_dict(saved_q['state_dict'])
        phi, pca = build_representation(q_model, q_data, q_targets, seed)
        np.savez_compressed(args.output/f'pca_{seed}.npz', mean=pca.mean_, components=pca.components_, phi=phi)
        curves, labels = training_samples(data, seed)
        x = trajectory_descriptor(curves, data['design_pinv'])
        sx, sy = scaler_parameters(data, x, phi)
        print(f'Seed {seed}: fitting mapper on 1300 samples, 1200 epochs', flush=True)
        model = fit_mapper(sx.transform(x), labels, sy.transform(phi), seed)
        # Only the left-half calibration pixels choose the operating point.
        mask = data['calibration_mask']
        cx = trajectory_descriptor(data['section_curves'][mask], data['design_pinv'])
        truth = data['section_labels'][mask]
        candidates = [(accuracy(truth, pt_distance(data, cx, dw)), dw) for dw in cfg['dynamic_weights']]
        best = max(a for a, _ in candidates)
        dw = min(d for a, d in candidates if abs(a-best) < 1e-10)
        dx = pt_distance(data, cx, dw)
        z = predict(model, sx.transform(cx))
        phi_z = sy.transform(phi)
        dp = ((z[:, None]-phi_z[None])**2).mean(2)
        candidates = [(accuracy(truth, dx+ow*dp), ow) for ow in cfg['output_weights']]
        best = max(a for a, _ in candidates)
        ow = min(w for a, w in candidates if abs(a-best) < 1e-10)
        saved = mapper_checkpoint(model, sx, sy, phi, seed, dw, ow)
        torch.save(saved, args.output/f'mapper_seed_{seed}.pt')
        metrics, predictions = evaluate_mapper(model, saved, data)
        (args.output/f'metrics_{seed}.json').write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding='utf-8')
        np.savez_compressed(args.output/f'predictions_{seed}.npz', **predictions)
        print(json.dumps({'seed': seed, 'dynamic_weight': dw, 'output_weight': ow,
                          'train_accuracy_percent': metrics['optimization_train']['phonon_accuracy_percent'],
                          'test_accuracy_percent': metrics['test']['phonon_accuracy_percent']}), flush=True)


if __name__ == '__main__':
    main()
