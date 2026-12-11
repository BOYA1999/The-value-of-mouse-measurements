"""Score the locked external list with the original paired-clearance checkpoints.

The prediction input contains structures and measured mouse values. New human
outcomes are not read. Two archived replays are run before predictions are saved.
"""
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
sys.path.insert(0, str(STUDY / "models"))
sys.path.insert(0, str(STUDY))
from predict_frozen import predict  # imports torch before other native runtimes
from reproduce import HUMAN_SHIFT, MOUSE_SHIFT
import numpy as np
import pandas as pd
import torch

MODELS = ["gnn_structure", "gnn_mouse_direct", "gnn_mouse_residual",
          "rf_structure", "rf_mouse", "mouse_linear", "median_offset"]
AUDIT = STUDY / "phase1_audit_20261208"
LEGACY = STUDY / "extension" / "external"
RELEASE = AUDIT / "冻结模型外部评估可用清单.csv"
STABLE_ID = ["source_id", "doi", "compound", "category"]
TOLERANCE = 2e-5  # tolerance for re-batching the original float32 graph inference


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_release():
    audited = json.loads((AUDIT / "审计清单校验.json").read_text(encoding="utf-8"))
    if sha(RELEASE) != audited["sha256"][RELEASE.name]:
        raise ValueError("External release differs from phase-one manifest")
    allowed = STABLE_ID + ["model_input_smiles", "MLM_uL_min_mg"]
    release = pd.read_csv(RELEASE, usecols=allowed, dtype=str, keep_default_na=False)
    if release.duplicated(["source_id", "compound"]).any() or len(release) != 86:
        raise ValueError("Invalid phase-one release identities")
    release["row_id"] = "new/" + release.source_id + "/" + release.compound
    release["smiles"] = release.model_input_smiles
    release["mouse_log"] = np.log10(release.MLM_uL_min_mg.astype(float))
    if not np.isfinite(release.mouse_log).all():
        raise ValueError("A released mouse value is missing or invalid")
    return release


def replay_inputs(campaign):
    # The published native complete-pair comparison is the original 95 or 515
    # rows; the external replay additionally checks the interspecies unit shifts.
    native_predictions = pd.read_csv(STUDY / "evaluation" / campaign / "compound_results.csv",
                                     usecols=["row_id", *MODELS], dtype={"row_id": str})
    native_file = "analysis_input.csv" if campaign == "expansion" else "asap_input.csv"
    native_inputs = pd.read_csv(STUDY / native_file, usecols=["split", "row_id", "mouse_log", "smiles"],
                                dtype={"row_id": str}).query("split == 'test'")
    native = native_predictions[["row_id"]].merge(native_inputs, on="row_id", validate="one_to_one")
    assert len(native) == len(native_predictions) == {"asap": 95, "expansion": 515}[campaign]
    native["row_id"] = "native/" + native.row_id
    native_predictions["row_id"] = "native/" + native_predictions.row_id
    native_ref = native_predictions.melt(id_vars="row_id", var_name="model", value_name="reference")

    old = pd.read_csv(LEGACY / "prediction_inputs.csv", usecols=["row_id", "mouse_log", "smiles"])
    old["row_id"] = "legacy/" + old.row_id
    old_ref = pd.read_csv(LEGACY / f"{campaign}_predictions.csv", usecols=["row_id", "model", "prediction"])
    old_ref["row_id"] = "legacy/" + old_ref.row_id
    old_ref = old_ref.rename(columns={"prediction": "reference"})
    assert len(old_ref) == len(old) * len(MODELS)
    return native, old, pd.concat([native_ref, old_ref], ignore_index=True)


def score(campaign, release, work):
    native, old, refs = replay_inputs(campaign)
    fields = ["row_id", "smiles", "mouse_log"]
    data = pd.concat([native[fields], old[fields], release[fields]], ignore_index=True)
    if not data.row_id.is_unique:
        raise ValueError("Duplicate inference row identifiers")
    shifted = ~data.row_id.str.startswith("native/") & (campaign == "expansion")
    output_shift = data[["row_id"]].assign(shift=np.where(shifted, -HUMAN_SHIFT, 0.0))
    data["mouse_log"] += np.where(shifted, MOUSE_SHIFT, 0.0)
    # The legacy CLI echoes these fields for reporting but does not read them
    # as features. paired_support=False means it never uses human labels for filtering.
    data = data.assign(dataset="frozen_inference", split="external", mouse_relation="eq",
                       human_relation="unavailable", human_log=np.nan, scaffold="", structure_key="")
    query = work / f"{campaign}_predictors.csv"
    results = work / f"{campaign}_native_scale.csv"
    data.to_csv(query, index=False)
    checkpoints = STUDY / "models" / campaign
    runtime = json.loads((checkpoints / "runtime.json").read_text(encoding="utf-8"))
    assert runtime["complete"] and runtime["config"]["seeds"] == [17, 41, 79]
    assert runtime["train_n"] == {"asap": 203, "expansion": 3531}[campaign]
    predict(SimpleNamespace(source=checkpoints, input=query, output=results, models=MODELS,
                            split="external", mouse_in_shift=0.0, human_out_shift=0.0, paired_support=False))
    scores = pd.read_csv(results, usecols=["row_id", "model", "prediction"]).merge(
        output_shift, on="row_id", validate="many_to_one")
    scores["pred_log10"] = scores.prediction + scores["shift"]
    checked = refs.merge(scores, on=["row_id", "model"], validate="one_to_one")
    assert len(checked) == len(refs)
    checked["difference"] = (checked.pred_log10 - checked.reference).abs()
    checked["replay_set"] = checked.row_id.str.partition("/")[0]
    checks = checked.groupby(["replay_set", "model"]).difference.agg(
        n_replayed="size", max_absolute_difference="max").reset_index()
    checks["tolerance"] = TOLERANCE
    checks["model_source"] = campaign
    assert len(checks) == 2 * len(MODELS)
    if not checks.max_absolute_difference.le(TOLERANCE).all():
        raise RuntimeError("Archived predictions diverged:\n" + checks.to_string(index=False))

    new = scores[scores.row_id.str.startswith("new/")][["row_id", "model", "pred_log10"]]
    # Identical physical-unit benchmark in both columns; no fitted parameters.
    identity = release[["row_id", "mouse_log"]].rename(columns={"mouse_log": "pred_log10"})
    identity["model"] = "mouse_identity"
    new = pd.concat([new, identity], ignore_index=True)
    new = release[["row_id", *STABLE_ID]].merge(new, on="row_id", validate="one_to_many")
    new["model_source"] = campaign
    assert len(new) == len(release) * (len(MODELS) + 1) and np.isfinite(new.pred_log10).all()
    return new[STABLE_ID + ["model_source", "model", "pred_log10"]], checks


def main():
    release = read_release()
    predictions, replays = [], []
    with tempfile.TemporaryDirectory(prefix="clearance_frozen_") as tmp:
        for campaign in ("asap", "expansion"):
            p, r = score(campaign, release, Path(tmp))
            predictions.append(p)
            replays.append(r)
    predictions = pd.concat(predictions, ignore_index=True)
    replays = pd.concat(replays, ignore_index=True)
    assert not predictions.duplicated(["source_id", "compound", "model_source", "model"]).any()
    predictions.to_csv(HERE / "core_predictions.csv", index=False, encoding="utf-8-sig")
    replays.to_csv(HERE / "core_replay_check.csv", index=False)
    files = [RELEASE, STUDY / "models" / "predict_frozen.py", STUDY / "models" / "fit.py",
             STUDY / "reproduce.py", Path(__file__), HERE / "core_predictions.csv", HERE / "core_replay_check.csv"]
    for campaign in ("asap", "expansion"):
        folder = STUDY / "models" / campaign
        files += [folder / "runtime.json", STUDY / "evaluation" / campaign / "compound_results.csv",
                  LEGACY / f"{campaign}_predictions.csv"]
        files += sorted(f for f in (folder / "weights").iterdir() if f.suffix in (".pt", ".joblib"))
    notes = dict(native_unit="log10 uL/min/mg microsomal protein for all released predictions",
                 mouse_input_multiply_expansion=10**MOUSE_SHIFT, human_output_divide_expansion=10**HUMAN_SHIFT,
                 seeds=[17, 41, 79], identity="Unfitted HLM=MLM in identical external units",
                 replay_sets={"native": "archived complete-pair campaign test predictions",
                              "legacy": "all archived literature-panel predictions including stereochemical variants"},
                 new_human_values_loaded=False, torch_version=str(torch.__version__),
                 inference_device="cuda" if torch.cuda.is_available() else "cpu",
                 sha256={str(p.relative_to(STUDY)): sha(p) for p in files})
    (HERE / "core_manifest.json").write_text(json.dumps(notes, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{len(predictions)} released predictions; {len(replays)} archived model/campaign replay checks")


if __name__ == "__main__":
    main()
