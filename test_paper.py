"""Check exact manuscript pixel counts from model inference, not saved predictions."""
import json
import torch
from evaluate_paper import ROOT, evaluate_paper


def main():
    torch.set_num_threads(4)
    actual = evaluate_paper()
    expected = json.loads((ROOT/'results/paper_reference.json').read_text(encoding='utf-8'))
    assert actual['seed'] == expected['seed']
    assert actual['benchmark_version'] == expected['benchmark_version']
    for name, ref in expected['pixel_metrics'].items():
        result = actual['pixel_metrics'][name]
        assert result['n_pixels'] == ref['n_pixels'], (name, result)
        assert result['n_correct'] == ref['n_correct'], (name, result)
    print('PASS: manuscript counts 34614 / 38705 / 988 out of 43452 pixels.')


if __name__ == '__main__':
    main()
