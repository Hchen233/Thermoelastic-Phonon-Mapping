# Data

marmousi13_continuous.npz is the included manuscript Figure 6 dataset. section_geometry.npz provides geometry for generate_section_data.py.

Optional q_pretraining.npz, phonon_targets13.npz and original marmousi13.npz are restored from the historical v1.0.4-submission Release:

    python data/restore_data.py --parts-dir path/to/release-assets

The original marmousi13.npz does not replace the continuous dataset. See ../docs/PAPER_PROTOCOL.md.


