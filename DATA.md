# Data and models

The default manuscript experiment uses data/marmousi13_continuous.npz and models/paper/. It reproduces 79.660315%, 89.075301% and 2.273773% for seed 20260928.

The NPZ contains clean_curves[13,25,3], design_pinv[4,25], section_curves[86751,25,3], section_labels[86751], calibration_mask, test_mask, trajectory_mean and trajectory_scale. The left calibration count is 43299; the right test count is 43452. Each clean curve is a synthetic 5-by-5 pressure/temperature trajectory for Vp, Vs and density. Section labels and observations are synthetic. See docs/PAPER_PROTOCOL.md.

models/paper/ contains the matched MLP checkpoint with scalers, frozen targets and continuous-calibration weights, and the class-deranged checkpoint with its supervision permutation. Both load with torch.load(weights_only=True).

Optional upstream q_pretraining.npz, phonon_targets13.npz and original marmousi13.npz are restored from the historical v1.0.4-submission Release. The original and continuous sections have the same shapes but different labels and observations. models/marmousi13/ and results/reference.json describe the original benchmark. results/paper_reference.json is the manuscript reference.

Marmousi provenance and license are retained in licenses/. Spectrum links and recorded terms are in data/phonon_sources13.json; export provenance is retained in data/. Petretto pretraining redistribution terms remain unconfirmed. MIT covers original code and does not grant additional third-party data rights.

MANIFEST.json records exact default experiment bytes and SHA-256. Entries marked profile=legacy are required only for optional historical/upstream checks.

