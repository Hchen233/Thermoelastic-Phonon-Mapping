# Thermoelastic–Phonon Mapping

Reproducible source package for phonon-spectrum reconstruction and 13-class mineral identification on a controlled Marmousi thermoelastic model.

## Method

The workflow has two stages:

1. A one-dimensional dilated residual network reconstructs masked phonon frequency curves from visible frequencies, a visibility mask, and q-position encoding.
2. A frozen phonon model supplies PCA target representations for a 12 → 64 → 64 → 8 mapping MLP. Thermoelastic and phonon distances are fused for mineral identification.

The implementation is in phonon_core/; paper-facing wrappers are in src/; runnable entry points are in the repository root and experiments/.

## Installation

Install the dependencies listed in requirements.txt. The validated environment is recorded in environment_verified.json.

## Reproduce the released experiment

Download all .partNNN assets from the v1.0.1-submission Release, then run:

    python data/restore_data.py --parts-dir path/to/release-assets
    python test_project.py
    python evaluate.py --check-phonon

The six validated checkpoints are included under models/phonon/ and models/marmousi13/. MANIFEST.json records the expected SHA-256 hashes after data restoration.

## Training

    python train_phonon.py --device cpu --seeds 20260927
    python train_marmousi13.py --seeds 20260927 --q-model-dir artifacts/retrained_phonon
    python evaluate.py --model-dir artifacts/retrained_marmousi13 --q-model-dir artifacts/retrained_phonon --check-phonon

The mismatched-supervision control is run with:

    python evaluate.py --mismatch-control --output artifacts/mismatch_control

## Reported results

Across seeds 20260927, 20260928, and 20260929, the saved-model Marmousi test accuracies are 87.8947%, 89.1651%, and 89.9268%; the mean is 88.9955%. Exact per-seed values and reconstruction metrics are stored in results/reference.json.

## Data and licensing

Array definitions and provenance are documented in DATA.md and docs/DATA_AND_LICENSE.md. Original code is released under the MIT License. Third-party spectra, Marmousi-derived inputs, and other upstream materials remain subject to their respective terms.


