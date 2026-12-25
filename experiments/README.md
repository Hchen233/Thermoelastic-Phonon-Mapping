# Experiments

The runnable training and evaluation entry points remain at the repository
root for backward compatibility with the original validated package. This
directory is the paper-oriented organization layer:

- `train_phonon.py` — phonon reconstruction training;
- `train_mapping.py` — 13-class mapping-network training;
- `random_pairing.py` — negative/mismatched supervision control;
- `identification_test.py` — saved-model evaluation and sanity checks.

Run from the repository root so that `phonon_core/` is importable.
