# Thermoelastic–Phonon Mapping

Code and frozen models for the manuscript's continuous-strata mineral identification experiment.

## Reproduce the manuscript

    python -m pip install -r requirements.txt
    python test_project.py
    python evaluate.py

The continuous_strata_v1 dataset and both Figure 6 checkpoints are included. No Release download is needed for these commands.

| Method | Correct / test pixels | Accuracy |
|---|---:|---:|
| Thermoelastic distance | 34614 / 43452 | 79.660315% |
| Matched phonon fusion | 38705 / 43452 | 89.075301% |
| Class-deranged control | 988 / 43452 | 2.273773% |

These are the manuscript's 79.66%, 89.08%, and 2.27% for mapper seed 20260928 and observation seed 20261008. The 89.08% is a single-seed result. It is not the three-seed mean. Outputs are in artifacts/paper_evaluation/. Reference counts: results/paper_reference.json.

## Protocol

Input: synthetic 25-state thermoelastic trajectories on a continuous 13-class Marmousi-derived geometry. The left calibration pixels select the distance and fusion weights; the right 43452 rock pixels are held out. Predictions receive no spatial cleanup. The mismatch model uses a fixed class derangement with the original decoding dictionary and matched-model fusion weight. See docs/PAPER_PROTOCOL.md.

## Retraining and data generation

Optional upstream NPZ inputs are available as eight binary parts from the historical [v1.0.4-submission Release](https://github.com/Hchen233/Thermoelastic-Phonon-Mapping/releases/tag/v1.0.4-submission).

    python data/restore_data.py --parts-dir path/to/release-assets
    python train_phonon.py --device cpu --seeds 20260928
    python train_marmousi13.py --seeds 20260928 --q-model-dir artifacts/retrained_phonon
    python train_mismatch.py --model-dir artifacts/retrained_marmousi13
    python evaluate.py --model-dir artifacts/retrained_marmousi13

The exact manuscript counts are verified using the supplied frozen checkpoints. New training may depend on runtime numerical behavior. To regenerate the continuous observations from the original inputs and supplied geometry, run python generate_section_data.py; outputs go to results/regenerated_section/.

## Historical experiment

The original data/marmousi13.npz and results/reference.json are retained as a historical benchmark. They give 83.9018%, 88.9955%, and 3.5510% across three seeds and do not describe Figure 6. After restoring upstream data, run:

    python evaluate.py --legacy --check-phonon

The spectral reconstruction and original mapping-regression experiments also use these upstream inputs.

## Licensing

Original code: MIT. Third-party data retain upstream terms; see DATA.md and licenses/. The upstream Petretto redistribution terms remain to be verified. MIT does not relicense third-party spectra.


