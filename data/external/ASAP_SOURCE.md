# ASAP / Bienta external cohort

Scheen J, MacDermott-Opeskin H, Chodera J, et al. *ASAP-Polaris-OpenADMET blind challenge data*, version 2, June 3, 2025. Source file ADMET.csv is reproduced under CC BY 4.0. No source values or structures were changed in the raw file. https://doi.org/10.5281/zenodo.15582067

The 60,635 source bytes were recovered from the local project archive and checked against the official Zenodo MD5 d5e7c48c42b7ce3efed7e7b9b18bd1c9. The SHA-256 is 3388480e9a312c17c9b621352f9414b0456ac19fc44604570e82a112e2200603. The Zenodo page identifies the Hugging Face deposition as identical. https://zenodo.org/records/15582067

Human and mouse measurements are intrinsic clearance in microlitres per minute per milligram of microsomal protein. Both assays were run by Bienta. The data release documents a lower reliable limit of 10 for both assays. Numeric values below 10 had been retained in the old export. Evaluation of paired continuous responses requires both reported values to be at least 10. All below-limit and missing observations remain identifiable in the full ledger. The public source reports no upper cut-off in its known-issues section. https://polarishub.io/datasets/asap-discovery/antiviral-admet-2025-unblinded

The microsomal assay protocol is archived at https://doi.org/10.17504/protocols.io.5qpvokdb9l4o/v1. The challenge report describing the split is available at https://doi.org/10.1021/acs.jcim.5c02106.

Run python prepare_asap.py to reconstruct the ledger, exact-pair table and audit. Run python prepare_asap.py --retrieve to retrieve the versioned raw file if absent. The output preserves each original CXSMILES and sample identifier. RDKit fragment-parent normalization and uncharging supply auxiliary identifiers for duplicate checks. A shared connectivity block may include different stereoisomers. Keep source stereochemistry and replicate identities available for interpretation. The exact-pair table retains every eligible source row without averaging or collapsing records.

An earlier local feasibility study examined the September 2026 ASAP release and its assay substitution question. It required at least 300 eligible rows to develop a model using ASAP alone. The available 228 earlier rows did not meet that criterion. In the current study, ExpansionRx supplies the main development campaign and ASAP is an external campaign. Prior access to published target labels precludes a claim of prospective blinding.
