# Manuscript identification protocol

Figure 6 uses data/marmousi13_continuous.npz (continuous_strata_v1), observation seed 20261008 and mapper seed 20260928. Inputs and checkpoints are copied byte-for-byte from the author's saved continuous benchmark and original class-deranged experiment.

The existing trained network weights are reused. Left-half calibration (43299 rock pixels) selects dynamic_weight=0.0003 and output_weight=10. Right-half testing uses 43452 pixels at x>=8.5 km. Water is excluded; predictions are not smoothed. The matched score is D_x + 10 D_s.

The generator uses rock-normalized Gaussian-smoothed original Marmousi Vp (sigma 3,6), equal-volume quantile strata, fixed class order, and removes islands of at most 9 pixels. Class-conditional residual statistics come from original left calibration observations only. Noise fields are generated separately across partitions; spatial variance fraction is 0.85. These are controlled synthetic labels and 25-state trajectories, not independent measured mineral compositions or direct raw SEG-Y inputs.

The mismatch network is trained with a fixed all-class derangement and evaluated against the original unpermuted prototypes at the matched-model fusion weight. This measures the specified correspondence disruption; its score should be described with this protocol.

The default evaluation infers new predictions from input trajectories and model weights. Reference counts are used only by the test. Expected counts: 34614, 38705 and 988 out of 43452.

Continuous matched accuracies across seeds 20260927/928/929: 88.009758%, 89.075301%, 89.903802%; mean 88.996287%. Figure 6 uses 20260928. Historical results/reference.json describes a different original dataset, with matched mean 88.995520%.
