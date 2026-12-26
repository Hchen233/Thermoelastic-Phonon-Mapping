"""Integrity, material-split, model-loading and full saved-model evaluation checks."""
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import torch

from evaluate import evaluate_project
from phonon_core.pretraining import load_arrays
from phonon_core.recognition import training_samples

ROOT = Path(__file__).resolve().parent


def main():
    import sys
    if '--legacy' not in sys.argv:
        from test_paper import main as paper_test
        manifest = json.loads((ROOT/'MANIFEST.json').read_text(encoding='utf-8'))
        for entry in manifest['files']:
            if entry.get('profile') == 'legacy':
                continue
            path = ROOT/entry['path']
            assert path.is_file(), f'Missing: {path}'
            raw = path.read_bytes()
            assert len(raw) == entry['bytes'], f'Changed size: {path}'
            assert hashlib.sha256(raw).hexdigest() == entry['sha256'], f'Changed: {path}'
        paper_test()
        return
    torch.set_num_threads(4)
    manifest = json.loads((ROOT/'MANIFEST.json').read_text(encoding='utf-8'))
    for entry in manifest['files']:
        path = ROOT/entry['path']
        assert path.is_file(), f'Missing: {path}'
        assert hashlib.sha256(path.read_bytes()).hexdigest() == entry['sha256'], f'Changed: {path}'
    q_data = load_arrays(ROOT/'data/q_pretraining.npz')
    groups = [set(q_data['material'][q_data['split'] == s].tolist()) for s in range(3)]
    assert [len(g) for g in groups] == [1201, 138, 180]
    assert all(not groups[i] & groups[j] for i in range(3) for j in range(i))
    data = load_arrays(ROOT/'data/marmousi13.npz')
    targets = load_arrays(ROOT/'data/phonon_targets13.npz')
    assert len(data['classes']) == 13 and targets['curves_cm1'].shape == (13, 3, 32, 49)
    assert np.array_equal(data['classes'], targets['classes'])
    assert not np.any(data['calibration_mask'] & data['test_mask'])
    assert np.all(data['calibration_mask'] | data['test_mask'])
    for seed in [20260927, 20260928, 20260929]:
        _, labels = training_samples(data, seed)
        assert np.array_equal(np.bincount(labels), np.full(13, 100))
    reference = json.loads((ROOT/'results/reference.json').read_text(encoding='utf-8'))
    with tempfile.TemporaryDirectory(prefix='marmousi13_test_') as output:
        summary = evaluate_project(output=output, check_phonon=True)
    for row in summary['results']:
        expected = reference['seeds'][str(row['seed'])]
        assert row['classification']['optimization_train']['n_correct'] == 1300
        for split in ['optimization_train', 'calibration', 'test']:
            for key in ['no_phonon_accuracy_percent', 'phonon_accuracy_percent']:
                assert abs(row['classification'][split][key]-expected['classification'][split][key]) < .03, (row['seed'], split, key)
        for split in ['train', 'validation', 'test']:
            assert abs(row['phonon_reconstruction'][split]['network_rmse_cm1']-expected['phonon_reconstruction'][split]['network_rmse_cm1']) < .002
    print('PASS: files, disjoint materials, 13 classes, 1300 training samples, all six model loads, reconstruction and classification results.')


if __name__ == '__main__':
    main()
