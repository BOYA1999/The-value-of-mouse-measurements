# Reproducing the paired microsomal clearance study

Run commands from this directory in a working copy. The launcher resolves scripts relative to its own file, so paths containing spaces or non-ASCII characters are supported. Analysis stages replace their corresponding generated tables and figures. The original source snapshots are verified against recorded checksums.

## Environment

The recorded run used CPython 3.12.0, RDKit 2026.03.3, PyTorch 2.11.0+cu128 and an NVIDIA GeForce RTX 5070. requirements.txt records the tested public package versions. In a clean virtual environment, install them with the following command.

```powershell
python -m pip install -r requirements.txt
```

To reproduce the tested CUDA build, first install torch==2.11.0 from the official PyTorch CUDA 12.8 wheel index, then install the requirements. On a CPU system the graph model and frozen encoder accept --device cpu. The saved tabular results may differ numerically across hardware and dependency versions. Fixed seeds and group assignments are recorded in the model outputs. Keep raw CSV line endings and contents intact when copying the snapshots.

## Full study run

```powershell
python reproduce.py all --download-foundation
```

The data stage fetches missing official source files and verifies their identity. ExpansionRx uses Zenodo record 21504733 and the pinned mirrored revision specified in data/expansion/fetch_and_verify.py. ASAP uses ADMET.csv from record 15582067. Each source script preserves the original challenge split. The preparation script writes analysis_input.csv and asap_input.csv, the source-row audit ledgers and cross-campaign connectivity check.

The full training stage fits two native model suites, writes the source weights to models/expansion/weights and models/asap/weights, and applies the frozen models in both directions. The encoder stage obtains six files at the exact IBM MoLFormer revision and checks all six SHA-256 values before running the bundled remote-code model offline. The embedding pool is formed from chemical structures. Human measurements are used downstream for supervised readout fitting and evaluation.

| Source | Persistent record |
|---|---|
| OpenADMET–ExpansionRx | https://doi.org/10.5281/zenodo.21504733 |
| ASAP | https://doi.org/10.5281/zenodo.15582067 |
| IBM MoLFormer snapshot | https://huggingface.co/ibm-research/MoLFormer-XL-both-10pct/tree/361063d0ad524ef77cf39b08469f6be770dc550f |

For a complete local copy with all six original encoder files in their standard Hugging Face cache, run `python reproduce.py all --offline`. An explicit encoder folder can be supplied with `--snapshot PATH`. If the archived embedding array and index are available, `--reuse-embeddings` checks the array against its recorded digest and reruns ridge tuning/evaluation without loading the encoder. Omit this flag for a fresh structure-to-embedding run. When saved model weights are present, `--resume` permits reuse only when the training hash and configuration match. If the compact distribution omits forests or neural weights, rebuilding with the train stage restores them.

## Individual stages

```powershell
python reproduce.py all --dry-run --offline --reuse-embeddings
python reproduce.py check
```

The first command prints the full ordered list of subprocesses. The second verifies that native and transfer compound-level outputs have 515 and 95 unique held-out pairs in the appropriate target campaigns. Run a single stage with `python reproduce.py STAGE`. Each single stage assumes its upstream outputs already exist.

| Stage | Main inputs | Output destination |
|---|---|---|
| data | Official raw CSV, official partition IDs | Native inputs and identity audits in the study root |
| train | Both native inputs | models/expansion, models/asap, models/expansion_to_asap, models/asap_to_expansion |
| evaluate | Native and frozen target-test predictions | Four evaluation subdirectories, paired metrics, similarity strata and bootstrap intervals |
| support | Fitted source weights, exact target-training pairs | support_predictions.csv in each transfer directory |
| calibrate | Frozen support and target-test predictions | recalibration.csv and calibration_support_ids.csv |
| coverage | Full held-out records, native predictions, native training structures | bounds tables, missingness_sensitivity.csv and practical_comparator tables |
| confirm | Native compound_results.csv from the evaluate stage | confirmation.csv |
| foundation | Pinned weights or embeddings, native validation assignments | foundation encoder manifest, selected penalties, predictions and metrics |
| external-paper | Primary Table 1 and synthetic identities, ChEMBL35 structure reference, both frozen model suites | evaluation/primary_audit, two prediction tables and seven-model comparisons |
| figures | Evaluation summaries and confirmation.csv | figures/Figure1, figures/Figure2, each in PDF and PNG |
| check | Generated reports, test IDs and predictions | Terminal verification of expected files and primary populations |

The support set contains 203 ASAP and 3,531 ExpansionRx exact training pairs. The calibration replay uses 100 seeded draws from target training, then scores the untouched target test fold. For mouse availability and censored human values, bounds/evaluate_bounds.py operates on all native held-out structures, followed by missingness_sensitivity.py. The practical comparator independently fits structure-only forests using all eligible single-human training labels and compares them with the mouse-assisted fallback strategy.

## Fixed-weight projection

models/predict_frozen.py loads the source runtime metadata and model-specific weights without refitting. The following commands produce the two calibration support tables.

```powershell
python reproduce.py support
python reproduce.py calibrate
```

Its --input table requires dataset, split, row_id, smiles, structure_key, scaffold, human_log, mouse_log, human_relation and mouse_relation. Mouse-assisted predictions require finite exact mouse log10 clearance. The optional --paired-support flag also requires an exact measured human result, solely to select records for a labeled comparison. Fitted graph weights consume the molecular representation and, where applicable, the mouse readout. The exported predictions are three-seed ensemble means in target-native log10 units. The training-only affine and offset calibrations have a single deterministic fit.

The command below illustrates a projection to an additional cohort that has been curated into paired_input.csv, with measurements already expressed in the ASAP source units. Set --split to its actual partition value. Check molecule connectivity against the source training population and verify the two assay definitions before interpreting the results.

```powershell
python models/predict_frozen.py --source models/asap --input paired_input.csv --split external --output transfer_predictions.csv --models gnn_structure gnn_mouse_direct gnn_mouse_residual rf_structure rf_mouse mouse_linear median_offset
```

For data in a different unit system, --mouse-in-shift adds a constant to the target's mouse log10 before passing the value to the source model. --human-out-shift adds a constant to the source prediction to express it in target human units. The ExpansionRx-to-ASAP sensitivity uses +log10(3.915) and -log10(1.17), respectively. The reverse transfer uses the opposite signs. These constants enact the stated physiological scaling convention. The two native experiments each use their own native scale throughout.

models/METHODS.md details featurization, model selection, training seeds and graph architecture. The individual dataset directories contain their source ledgers and qualification rules.

## Independent primary-paper series

`python reproduce.py external-paper` rebuilds and predicts the Koovits et al. sulfonamide-series sensitivity study from the supplied primary table transcription and supplement-based, numbered compound identities. All human and mouse clearances are from the paper's Table 1. Of the 23 listed compounds, 16 have exact positive paired values and 14 have unambiguous verified structures. Compound 16 has conflicting substituent descriptions and compound 28 has unresolved sulfoxide configuration. The native assay unit is µL/min/mg microsomal protein.

The launcher obtains the unscaled mouse microsomal ChEMBL35 Parquet file at OpenADMET commit c95aff3aa35e0adfb2f684889b495d39948fdf71 if absent. It verifies SHA-256 48a24abaf058c09c52d1e61b04a191fb90e8297a44b0480574a02eee5e4676c0. The four columns used to corroborate structures are publication DOI, molecule registry number, canonical SMILES and InChIKey. Compound numbers link those verified identities to the published measurements. The separate numerical audit in crosscheck_rsc.py is outside this identity-and-prediction workflow.

| Role | Source |
|---|---|
| Measurements and assay methods | https://doi.org/10.1039/D0MD00165A |
| Numbered synthetic identities | https://www.rsc.org/suppdata/d0/md/d0md00165a/d0md00165a2.pdf |
| Independent structure references | https://github.com/OpenADMET/data-catalogs/blob/c95aff3aa35e0adfb2f684889b495d39948fdf71/catalogs/activities/ChEMBL_Microsomal/ChEMBL35_Microsome/unscaled/ChEMBL_MLM_CL_unscaled_raw.parquet |

The 14 molecules span eight Murcko scaffolds and have zero connectivity overlap with the two campaigns. Both sources contribute seven frozen predictors. The ASAP unit shifts are zero, and the ExpansionRx shifts match the ExpansionRx-to-ASAP sensitivity. score_frozen.py reports paired molecule-weighted MAE and within-twofold differences over 5,000 bootstrap draws of the eight scaffolds with replacement. With one chemical series and eight groups, these percentile intervals are exploratory.
