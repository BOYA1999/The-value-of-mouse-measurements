"""Rebuild the structure-only exposure audit for the current external release."""
import argparse
from io import BytesIO
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import RDLogger
from tokenizers import Tokenizer

from audit import HERE, STUDY, pubchem_panels, sha, structure


def trained_inputs():
    foundation = STUDY / "foundation"
    index = pd.read_csv(foundation / "embedding_index.csv").set_index("smiles", verify_integrity=True)
    expected = pd.read_csv(foundation / "metrics.csv", usecols=["dataset", "n_train"]).drop_duplicates().set_index("dataset")
    result = {}
    cols = ["split", "smiles", "human_relation", "mouse_relation", "human_log", "mouse_log"]
    for label, filename in [("expansion", "analysis_input.csv"), ("asap", "asap_input.csv")]:
        df = pd.read_csv(STUDY / filename, usecols=cols)
        train = df[(df.split == "train") & (df.human_relation == "eq") & (df.mouse_relation == "eq")
                   & np.isfinite(df.human_log) & np.isfinite(df.mouse_log)]
        assert len(train) == expected.loc[label, "n_train"]
        result[label] = set(index.loc[train.smiles, "input_smiles"])
    return result, index


def tokenizer_audit(snapshot, manifest, inputs, index):
    for filename in ("tokenizer.json", "tokenizer_config.json", "config.json"):
        assert sha(snapshot / filename) == manifest["model_files_sha256"][filename]
    tokenizer = Tokenizer.from_file(str(snapshot / "tokenizer.json"))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    unk_id = tokenizer.token_to_id("<unk>")
    assert unk_id is not None
    lengths = json.loads((snapshot / "config.json").read_text())["max_position_embeddings"]
    indexed = index.drop_duplicates("input_smiles").set_index("input_smiles")
    inputs_union = sorted(set(inputs) | set(indexed.index))
    encoded = tokenizer.encode_batch(inputs_union)
    counts = {s: (len(enc.ids), enc.ids.count(unk_id)) for s, enc in zip(inputs_union, encoded)}
    assert all(counts[s] == (row.tokens, row.unknown_tokens) for s, row in indexed.iterrows())
    return counts, lengths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=HERE.parent / "冻结模型外部评估可用清单.csv")
    parser.add_argument("--pubchem-directory", type=Path, default=STUDY.parent)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    RDLogger.DisableLog("rdApp.*")
    raw = args.input.read_bytes()
    cols = ["source_id", "doi", "compound", "category", "inchikey", "model_input_smiles"]
    out = pd.read_csv(BytesIO(raw), usecols=cols, dtype=str, keep_default_na=False)
    assert len(out) and not out[["source_id", "compound", "model_input_smiles"]].eq("").any().any()
    assert not out.duplicated(["source_id", "compound"]).any()
    out["source_csv_sha256"] = hashlib.sha256(raw).hexdigest()
    parsed = out.model_input_smiles.map(structure)
    assert all(parsed.notna())
    out["model_input_standard_inchikey"] = parsed.str[0]
    out["encoder_input_nonisomeric_smiles"] = parsed.str[1]
    out["master_key_matches_model_input_key"] = out.inchikey == out.model_input_standard_inchikey
    encoded = out.encoder_input_nonisomeric_smiles
    out["cohort_rows_sharing_encoder_input"] = out.groupby("encoder_input_nonisomeric_smiles").compound.transform("size")
    out["cohort_sources_sharing_encoder_input"] = out.groupby("encoder_input_nonisomeric_smiles").source_id.transform("nunique")
    train, index = trained_inputs()
    for label, known in train.items():
        out[f"input_seen_in_{label}_supervised_train"] = encoded.isin(known)
    manifest = json.loads((STUDY / "foundation" / "encoder_manifest.json").read_text())
    snapshot = args.checkpoint or (Path.home() / ".cache/huggingface/hub" /
                ("models--" + manifest["repository"].replace("/", "--")) / "snapshots" / manifest["revision"])
    counts, limit = tokenizer_audit(snapshot, manifest, encoded, index)
    out["tokens_including_special"] = encoded.map(lambda s: counts[s][0])
    out["unknown_tokens"] = encoded.map(lambda s: counts[s][1])
    out["max_position_embeddings"] = limit
    out["within_checkpoint_token_limit"] = out.tokens_including_special <= limit
    exact, noniso, info = pubchem_panels(args.pubchem_directory)
    prior = json.loads((HERE / "audit_provenance.json").read_text())
    assert {r["aid"]: r["sha256"] for r in info} == {r["aid"]: r["sha256"] for r in prior["public_panels"]}
    out["four_panel_key_CIDs"] = out.model_input_standard_inchikey.map(lambda s: "|".join(sorted(exact.get(s, set()))))
    out["four_panel_nonisomeric_CIDs"] = encoded.map(lambda s: "|".join(sorted(noniso.get(s, set()))))
    out["checkpoint_pretraining_membership"] = "unknown_no_checkpoint_member_list"
    out["historic_pubchem_zinc15_membership"] = "unresolved_no_historic_structure_manifest"
    out["pubchem_parent_evidence"] = np.where(out.four_panel_key_CIDs.ne(""), "confirmed_in_panel", "unresolved")
    out["checkpoint_revision"] = manifest["revision"]
    out.to_csv(HERE / "new_series_input_audit.csv", index=False)
    print("rows", len(out), "unique_encoder_inputs", encoded.nunique(), "sources", out.source_id.nunique(),
          "train_hits", [int(out[f"input_seen_in_{label}_supervised_train"].sum()) for label in train],
          "panel_hits_exact/noniso", [int(out[col].ne("").sum()) for col in ["four_panel_key_CIDs", "four_panel_nonisomeric_CIDs"]],
          "token_range", [int(out.tokens_including_special.min()), int(out.tokens_including_special.max())],
          "unknown_tokens", int(out.unknown_tokens.sum()), "exceeding_length", int((~out.within_checkpoint_token_limit).sum()),
          "input_sha256", out.source_csv_sha256.iloc[0])


if __name__ == "__main__":
    main()
