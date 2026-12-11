# Mouse measurements and human microsomal clearance

Analysis and reproduction code for **The value of mouse measurements for predicting human liver microsomal intrinsic clearance in partially tested discovery series**.

## Quick start

Use Python 3.12 and the tested versions in `requirements.txt`.

```bash
python -m pip install -r requirements.txt
python reproduce.py all --dry-run --offline --reuse-embeddings
```

The dry run checks the analysis entry points without downloading data or training models. For the two public campaigns, the data stage retrieves the original assay releases and verifies their checksums:

```bash
python reproduce.py data
python reproduce.py all --download-foundation
```

See [REPRODUCE.md](REPRODUCE.md) for the ordered stages, hardware, unit transformations, held-out populations, and optional CPU operation. Some stages require additional curated inputs described below.

## Inputs and reproducibility archive

This code repository is complemented by `Reproducibility_Data_and_Code.zip` in the submission materials. The archive supplies curated literature transcriptions, frozen predictions, fitted checkpoints, input ledgers, and checksums. Extract that archive into a working directory and overlay the files from this repository, preserving the directory structure. The ZIP and numerical input/output files are distributed separately from this code repository.

The primary public assay sources are:

- ExpansionRx: https://doi.org/10.5281/zenodo.21504733
- ASAP/Bienta: https://doi.org/10.5281/zenodo.15582067
- Pinned MoLFormer weights: https://huggingface.co/ibm-research/MoLFormer-XL-both-10pct/tree/361063d0ad524ef77cf39b08469f6be770dc550f

The two Zenodo source tables retain their source licenses. Literature transcriptions and pretrained models must be used with their original attribution and terms. This repository's code license does not replace third-party terms.

## Analysis map

| Area | Entry points | Required inputs |
|---|---|---|
| Native and cross-campaign comparisons | `reproduce.py`, `models/fit.py`, `evaluation/evaluate.py` | Official assay snapshots; generated native inputs |
| Full-batch bounds and assay priorities | `bounds/evaluate_bounds.py`, `extension/assay_audit/run_audit.py` | Native inputs and frozen predictions |
| Rat comparison and scale sensitivity | `extension/review_analyses/scale_rat/run.py` | Archived assay ledgers and fitted source models |
| Literature identity and endpoint audit | `phase1_audit_20261208/` | Curated primary-paper transcriptions and structure catalogues |
| Frozen independent validation | `phase2_frozen_validation/frozen_core.py`, `summarize_frozen.py` | Locked 86-compound roster, assay inputs, source checkpoints |
| Selective human-result availability | `phase3_missingness/simulate_missingness.py`, `observed_availability.py` | Complete native paired panels and frozen predictions |
| Mouse-only calibration comparisons | `phase4_mouse_calibration_20261210/core_calibration.py` | Locked literature roster and native training data |
| Both-source constant-offset sensitivity | `phase5_revision_20261210/offset/offset_sensitivity.py` | Locked roster and phase 2 frozen predictions |
| Missingness identification summary | `phase5_revision_20261210/s9/replay_s9.py` | Phase 3 simulation inputs/results |
| Figure reproduction | `figures/plot_results.py`, `figures/plot_figure2_submission_20261211.py` | Numeric evaluation summaries |

For completed inputs, the principal extension commands are:

```bash
python extension/run_revision.py check
python phase2_frozen_validation/summarize_frozen.py
python phase5_revision_20261210/offset/offset_sensitivity.py
python phase5_revision_20261210/s9/replay_s9.py
python figures/plot_figure2_submission_20261211.py --project . --output figure2_submission
```

The full-panel mean-offset calculation uses the observed human outcomes and is a retrospective diagnostic. Other-paper correction is a retrospective transfer sensitivity analysis. Neither should be treated as a prospective model-validation result. Model fits and analysis choices are detailed in the reproduction guides and source code.

## Verification

`CODE_MANIFEST.json` records SHA-256 values of the synchronized source files. Source syntax and the dry-run entry points were checked when this release was prepared. Full model retraining was not repeated for this code synchronization. Numeric validation uses the accompanying archive and the existing analysis checks.
