# Paired human and mouse microsomal clearance models

Run the commands in run_models.ps1 from the study directory after running prepare_data.py. Python package versions and the measured training set hash are in each runtime.json. The script imports PyTorch first to avoid conflicting OpenMP runtimes on Windows. Pass --resume to reuse saved fits with an identical code and training configuration.

Each predictions.csv contains original target identifiers, observed target-scale values and predictions. Average the three seed-specific predictions within each model before molecule-level scoring. The seeds are repeated algorithmic fits to the same observations. Each weights directory contains fitted models and per-epoch validation records. The two transfer directories contain frozen-model outputs converted to target units, with exact shifts in transport.json.

## Population

All models within a campaign use identical exact, positive paired HLM and MLM observations from its designated training partition. Responses and mouse covariates are native log10 intrinsic clearance. Target-campaign observations never enter source-model fitting, normalization or epoch selection. Every held-out structure receives a structure prediction. Every finite, exact measured mouse value permits conditional inference even if HLM is censored or missing. Primary scores condition on an exact, positive held-out pair and assume the same compound's MLM is available at inference.

## Models

Training-set constant, median human-minus-mouse offset, and least-squares human-on-mouse calibration provide reference predictions. Two random forests use 300 trees, half the features per node and a minimum leaf of two. Each uses 1,024 chiral radius-two Morgan fingerprint bits and 12 fixed-scale RDKit descriptors. The conditional forest adds measured mouse log clearance.

The graph network embeds eight categorical atom features (element, degree, formal charge, attached H, hybridization, aromaticity, ring membership and local chirality) and four directed bond features (order, conjugation, ring membership and stereo). Each of three width-64 residual layers applies SiLU to the sum of the neighbor representation and the linearly projected bond embedding, sums messages, then updates each atom from its prior representation and aggregate through a normalized two-layer network. Mean and size-adjusted sum pooling (sum divided by the square root of the atom count) are concatenated with twelve molecular descriptors and one scalar readout. The hidden readout width is 96. Layer and readout dropout are 0.08 and 0.10. The descriptors are molecular weight, cLogP, TPSA, donor, acceptor and rotatable-bond counts, total and aromatic ring counts, fraction sp3, heavy-atom count, formal charge and Labute surface area. Fixed scales are in fit.py. The network encodes local stereo and omits enhanced-stereo group descriptors.

The graph ablation shares architecture, seeds and training configuration. The scalar input is zero for gnn_structure and training-standardized measured MLM for gnn_mouse_direct. Both directly predict training-standardized HLM. A secondary conditional model, gnn_mouse_residual, predicts standardized HLM minus MLM and adds the measured MLM back. Its head receives the same features as the direct conditional model.

## Training and evaluation

All neural fits use SmoothL1 loss (beta 0.5 on standardized targets), AdamW (learning rate 0.0008, weight decay 0.001), gradient norm limit four and batches of 96. One training-only group shuffle split holds out 20% of unique scaffolds using seed 20261129. Each of seeds 17, 41 and 79 uses identical group assignments. The seed sets initialization and minibatch order. Native log10 HLM MAE on that holdout selects an epoch from one to 35, with patience seven. The network restarts from its original seed and fits all eligible training pairs for that many epochs. Scaling statistics are calculated strictly within each fit partition. Deterministic PyTorch mode is enabled. validation_assignments.csv identifies the complete development split. The three-seed ensemble mean represents one prediction per compound per architecture.

## Target-training support predictions

predict_frozen.py loads the saved source models and produces ensemble predictions, without model fitting, for a target campaign and split. For the transfer calibration experiment, run these from the study directory after both native fits finish.

```powershell
python models/predict_frozen.py --source models/expansion --input asap_input.csv --split train --output models/expansion_to_asap/support_predictions.csv --mouse-in-shift 0.5927317663939622 --human-out-shift -0.06818586174616162 --paired-support
python models/predict_frozen.py --source models/asap --input analysis_input.csv --split train --output models/asap_to_expansion/support_predictions.csv --mouse-in-shift -0.5927317663939622 --human-out-shift 0.06818586174616162 --paired-support
```

The paired-support flag restricts these outputs to records with both exact positive measurements. Target human outcomes determine eligibility only and are retained as observations in the output. They never enter model prediction.
