"""Audit the frozen MoLFormer evaluation without reading test outcomes for membership decisions.

From this folder: python audit.py
Optional --pubchem-directory points at a directory tree containing the four original AID CSVs.
The default searches this project's surrounding workspace for those exact filenames.
"""
import argparse
import hashlib
import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger, rdBase

HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1]
IDS = (1159394, 1224835, 1671196, 1671201)
WEIGHT_HASH = "0795977fe7192c4acdaf052f0e8464af57bc4bb59211271c5e61aaba2637b9c6"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@lru_cache(maxsize=None)
def structure(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Chem.MolToInchiKey(mol), Chem.MolToSmiles(mol, isomericSmiles=False)


def pubchem_panels(directory):
    """CID plus depositor structure, as supplied in the official assay CSV."""
    exact, noniso, info = defaultdict(set), defaultdict(set), []
    for aid in IDS:
        candidates = sorted(directory.rglob(f"pubchem_{aid}.csv"), key=lambda p: (len(str(p)), str(p)))
        if not candidates:
            raise FileNotFoundError(f"PubChem AID {aid} CSV missing")
        path = candidates[0]
        df = pd.read_csv(path, usecols=["PUBCHEM_CID", "PUBCHEM_EXT_DATASOURCE_SMILES"], dtype=str)
        df = df[df.PUBCHEM_CID.str.fullmatch("[0-9]+", na=False)].dropna().drop_duplicates()
        found = set()
        for row in df.itertuples():
            pair = structure(row.PUBCHEM_EXT_DATASOURCE_SMILES)
            if pair and pair[0]:
                accession = str(row.PUBCHEM_CID)
                exact[pair[0]].add(accession)
                noniso[pair[1]].add(accession)
                found.add(accession)
        info.append(dict(aid=aid, file=path.name, sha256=sha(path), unique_parsed_cids=len(found),
                         url=f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/assay/aid/{aid}/CSV"))
    return exact, noniso, info


def load_indexed_pairs():
    foundation = STUDY / "foundation"
    cols = ["dataset","row_id","split","smiles","structure_key","connectivity","scaffold",
            "human_relation","mouse_relation","human_log","mouse_log"]
    allrows = pd.concat([pd.read_csv(STUDY / path, usecols=cols, dtype={"row_id":str})
                         for path in ("analysis_input.csv", "asap_input.csv")], ignore_index=True)
    pairs = allrows[allrows.human_relation.eq("eq") & allrows.mouse_relation.eq("eq") &
                    allrows.human_log.notna() & allrows.mouse_log.notna()].copy()
    pairs = pairs.drop(columns=["human_log", "mouse_log", "human_relation", "mouse_relation"])
    index = pd.read_csv(foundation / "embedding_index.csv")
    pairs = pairs.merge(index, on="smiles", how="left", validate="many_to_one")
    ids = ["dataset", "row_id"]
    preds = pd.read_csv(foundation / "predictions.csv", usecols=ids+["structure_key"], dtype={"row_id":str})
    checked = pairs[pairs.split.eq("test")].merge(preds, how="outer", on=ids+["structure_key"],
                                                 indicator=True, validate="one_to_one")
    assert checked._merge.eq("both").all() and pairs.embedding_id.notna().all()
    return pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pubchem-directory", type=Path, default=STUDY.parent)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    RDLogger.DisableLog("rdApp.*")
    foundation = STUDY / "foundation"
    manifest = json.loads((foundation / "encoder_manifest.json").read_text())
    snapshot = args.checkpoint or (Path.home() / ".cache/huggingface/hub" /
               ("models--" + manifest["repository"].replace("/", "--")) / "snapshots" / manifest["revision"])
    hashes = {f:sha(snapshot/f) for f in manifest["model_files_sha256"]}
    assert hashes == manifest["model_files_sha256"] and hashes["model.safetensors"] == WEIGHT_HASH
    assert sha(foundation / "embeddings.npy") == manifest["embeddings_sha256"]
    pairs = load_indexed_pairs()
    train = pairs[pairs.split.eq("train")]
    test = pairs[pairs.split.eq("test")].copy()
    test["inchikey_from_parent_smiles"] = [structure(s)[0] for s in test.smiles]
    assert all(structure(s)[1] == saved for s, saved in zip(test.smiles, test.input_smiles))
    assert all(k[:14] == c for k,c in zip(test.inchikey_from_parent_smiles,test.connectivity))
    for dataset, group in test.groupby("dataset"):
        own = train[train.dataset.eq(dataset)]
        other = train[train.dataset.ne(dataset)]
        for column in ["input_smiles","connectivity","structure_key","scaffold"]:
            for name, ref in [("own_train",own),("other_campaign_train",other)]:
                test.loc[group.index, f"{column}_in_{name}"] = group[column].fillna("__acyclic__").isin(
                    ref[column].fillna("__acyclic__"))
    counts = test.groupby(["dataset","input_smiles"]).row_id.transform("size")
    test["test_rows_sharing_encoder_input_in_campaign"] = counts
    exact, noniso, info = pubchem_panels(args.pubchem_directory)
    test["pubchem_panel_standard_key_CIDs"] = ["|".join(sorted(exact.get(k, set()))) for k in test.inchikey_from_parent_smiles]
    test["pubchem_panel_nonisomeric_CIDs"] = ["|".join(sorted(noniso.get(k, set()))) for k in test.input_smiles]
    test["checkpoint_corpus_membership"] = "unresolved_no_checkpoint_member_list"
    test["pubchem_whole_database_membership"] = ["confirmed_via_panel" if v else "unresolved" for v in test.pubchem_panel_standard_key_CIDs]
    test["zinc15_parent_membership"] = "unresolved"
    test.sort_values(["dataset","row_id"]).to_csv(HERE/"evaluation_structure_audit.csv",index=False)
    # A descriptive robustness check on already published predictions; no fitting or new splits.
    pred = pd.read_csv(foundation / "predictions.csv", dtype={"row_id":str})
    observed = test[["dataset","row_id","input_smiles"]].merge(pred, validate="one_to_one")
    by_input = observed.groupby(["dataset","input_smiles"])
    assert (by_input.foundation_structure.max()-by_input.foundation_structure.min()).abs().max() < 1e-12
    delta = observed.ae_mouse - observed.ae_structure
    weighted = pd.concat([delta.groupby(observed.dataset).mean().rename("row_weighted_delta_mae"),
                          delta.groupby([observed.dataset,observed.input_smiles]).mean().groupby("dataset").mean().rename("encoder_input_weighted_delta_mae")], axis=1)
    weighted.to_csv(HERE/"representation_weight_sensitivity.csv")
    summaries = []
    for source, sub in test.groupby("dataset"):
        summaries.append(dict(campaign=source, test_rows=len(sub), resolved_source_identities=sub.structure_key.nunique(),
                              distinct_input_smiles=sub.input_smiles.nunique(), supervised_training_rows=int(train.dataset.eq(source).sum()),
                              n_collided_rows=int(sub.test_rows_sharing_encoder_input_in_campaign.gt(1).sum()),
                              overlap_own_train_input_rows=int(sub.input_smiles_in_own_train.sum()),
                              overlap_own_train_connectivity_rows=int(sub.connectivity_in_own_train.sum()),
                              overlap_other_train_input_rows=int(sub.input_smiles_in_other_campaign_train.sum()),
                              scaffold_shared_own_train_rows=int(sub.scaffold_in_own_train.sum()),
                              panel_standard_key_hit_rows=int(sub.pubchem_panel_standard_key_CIDs.ne("").sum()),
                              panel_noniso_hit_rows=int(sub.pubchem_panel_nonisomeric_CIDs.ne("").sum()),
                              unresolved_pretrain_rows=len(sub)))
    pd.DataFrame(summaries).to_csv(HERE/"campaign_summary.csv",index=False)
    watched = [foundation/name for name in ("predictions.csv","embeddings.npy","embedding_index.csv","encoder_manifest.json",
                                            "embed.py","evaluate.py")]
    watched.extend(STUDY/n for n in ("analysis_input.csv","asap_input.csv"))
    output = dict(repository=manifest["repository"], revision=manifest["revision"], rdkit=rdBase.rdkitVersion,
                  local_files_sha256={str(f.relative_to(STUDY).as_posix()):sha(f) for f in watched},
                  checkpoint_file_hashes=hashes, public_panels=info,
                  union_panel_standard_keys=len(exact), union_panel_nonisomeric_inputs=len(noniso),
                  union_panel_cids=len(set().union(*exact.values())),
                  joint_test_unique_encoder_inputs=test.input_smiles.nunique(), joint_test_unique_source_keys=test.structure_key.nunique(),
                  trainable_encoder_parameters=manifest["trainable_encoder_parameters"],
                  min_test_tokens=int(test.tokens.min()), max_test_tokens=int(test.tokens.max()),
                  unknown_test_tokens=int(test.unknown_tokens.sum()))
    (HERE/"audit_provenance.json").write_text(json.dumps(output,indent=2),encoding="utf-8")
    print(pd.DataFrame(summaries).to_string(index=False))
    print({k:v for k,v in output.items() if k.startswith(("union_","joint_"))})


if __name__ == "__main__":
    main()
