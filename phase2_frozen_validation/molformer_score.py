"""Generate label-free external predictions using the archived MoLFormer specification."""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
AUDIT = STUDY / "phase1_audit_20261208"
FOUNDATION = STUDY / "foundation"
sys.path.insert(0, str(STUDY))
from foundation import embed, evaluate
from reproduce import HUMAN_SHIFT, MOUSE_SHIFT
import numpy as np
import pandas as pd
from rdkit import Chem
from threadpoolctl import threadpool_limits


def encode_inputs(texts, model, tokenizer, device, batch_size):
    outputs = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        tokens = tokenizer(batch, return_tensors="pt", padding=True, truncation=False)
        if tokens.input_ids.shape[1] > model.config.max_position_embeddings:
            raise ValueError("Token limit exceeded")
        if (tokens.input_ids == tokenizer.unk_token_id).any():
            raise ValueError("Unexpected unknown token")
        with embed.torch.inference_mode():
            outputs.append(model(**tokens.to(device)).pooler_output.float().cpu().numpy())
    return np.vstack(outputs)


def main():
    archive = json.loads((FOUNDATION / "encoder_manifest.json").read_text(encoding="utf-8"))
    model_hashes = {f: embed.digest(embed.SNAPSHOT / f) for f in archive["model_files_sha256"]}
    assert model_hashes == archive["model_files_sha256"]
    assert archive["revision"] == embed.REVISION
    assert model_hashes["model.safetensors"] == embed.PUBLISHED_WEIGHT_HASH
    assert embed.digest(FOUNDATION / "embeddings.npy") == archive["embeddings_sha256"]
    frame_path = AUDIT / "冻结模型外部评估可用清单.csv"
    ident = ["source_id", "doi", "compound", "category"]
    external = pd.read_csv(frame_path, dtype={"compound": str},
                           usecols=ident + ["model_input_smiles", "MLM_uL_min_mg"])
    assert external.MLM_uL_min_mg.gt(0).all() and not external.duplicated(["doi", "compound"]).any()
    external["input_smiles"] = [Chem.MolToSmiles(Chem.MolFromSmiles(s), isomericSmiles=False)
                                for s in external.model_input_smiles]
    exposure = pd.read_csv(AUDIT / "pretraining" / "new_series_input_audit.csv", dtype={"compound": str})
    keys = ["doi", "compound"]
    real = external.set_index(keys)
    checked = exposure.set_index(keys).loc[real.index]
    assert np.array_equal(checked.encoder_input_nonisomeric_smiles, real.input_smiles)
    assert (checked.source_csv_sha256 == embed.digest(frame_path)).all()

    embed.torch.set_num_threads(2)
    embed.torch.manual_seed(20261129)
    device = embed.torch.device("cuda" if embed.torch.cuda.is_available() else "cpu")
    model, info = embed.AutoModel.from_pretrained(str(embed.SNAPSHOT), local_files_only=True,
                    trust_remote_code=True, deterministic_eval=True, output_loading_info=True)
    assert not info.get("missing_keys") and not info.get("mismatched_keys")
    model.eval().requires_grad_(False).to(device)
    tokenizer = embed.AutoTokenizer.from_pretrained(str(embed.SNAPSHOT), local_files_only=True,
                                                     trust_remote_code=True)
    embeddings = np.load(FOUNDATION / "embeddings.npy", allow_pickle=False)
    emb_index = pd.read_csv(FOUNDATION / "embedding_index.csv")
    control = emb_index.drop_duplicates("embedding_id").sort_values("embedding_id").head(archive["batch_size"])
    recomputed = encode_inputs(control.input_smiles.tolist(), model, tokenizer, device, archive["batch_size"])
    control_delta = float(np.max(np.abs(recomputed - embeddings[control.embedding_id])))
    assert control_delta < 2e-4, control_delta
    unique = sorted(set(external.input_smiles), key=lambda s: (len(s), s))
    new_embeddings = encode_inputs(unique, model, tokenizer, device, archive["batch_size"])
    assert np.isfinite(new_embeddings).all()
    external["embedding_id"] = external.input_smiles.map({s: len(embeddings) + i for i, s in enumerate(unique)})
    combined = np.vstack([embeddings, new_embeddings]).astype(float)
    lookup = emb_index.set_index("smiles", verify_integrity=True).embedding_id
    alpha_path = FOUNDATION / "alpha_selection.csv"
    original_path = FOUNDATION / "predictions.csv"
    selected = pd.read_csv(alpha_path).query("selected").set_index(["dataset", "model"], verify_integrity=True)
    historical = pd.read_csv(original_path, dtype={"row_id": str})
    summaries, predictions = [], []
    with threadpool_limits(limits=4):
        for source, filename in evaluate.SOURCES.items():
            legacy = pd.read_csv(STUDY / filename, dtype={"row_id": str})
            paired = (legacy.human_relation.eq("eq") & legacy.mouse_relation.eq("eq") &
                      np.isfinite(legacy.human_log) & np.isfinite(legacy.mouse_log))
            train = legacy[paired & legacy.split.eq("train")].copy()
            test = legacy[paired & legacy.split.eq("test")].copy()
            train["embedding_id"] = train.smiles.map(lookup)
            test["embedding_id"] = test.smiles.map(lookup)
            published = historical[historical.dataset.eq(source)].set_index("row_id").loc[test.row_id]
            assert len(train) == {"asap": 203, "expansion": 3531}[source]
            assert len(test) == {"asap": 95, "expansion": 515}[source]
            input_shift = MOUSE_SHIFT if source == "expansion" else 0.
            output_shift = -HUMAN_SHIFT if source == "expansion" else 0.
            external["mouse_log"] = np.log10(external.MLM_uL_min_mg) + input_shift
            query = pd.concat([test[["embedding_id", "mouse_log"]], external[["embedding_id", "mouse_log"]]],
                              ignore_index=True)
            for name, assist in [("foundation_structure", False), ("foundation_mouse", True)]:
                alpha = float(selected.loc[(source, name), "alpha"])
                predicted = evaluate.readout(evaluate.matrices(train, query, combined, assist), alpha)
                delta = float(np.max(np.abs(predicted[:len(test)] - published[name].to_numpy())))
                assert delta < 1e-8, (source, name, delta)
                summaries.append(dict(training_source=source, model=name, n_train=len(train), n_test=len(test),
                                      max_abs_historical_prediction_discrepancy=delta, frozen_alpha=alpha))
                result = external[ident].copy()
                result["training_source"] = source
                result["model"] = name
                result["prediction"] = predicted[len(test):] + output_shift
                result["unit_bridge"] = "mouse_x3.915_human_div1.17" if source == "expansion" else "native"
                predictions.append(result)
    final = pd.concat(predictions, ignore_index=True)
    assert len(final) == len(external) * 4 and np.isfinite(final.prediction).all()
    pred_path = HERE / "molformer_predictions.csv"
    final.to_csv(pred_path, index=False, encoding="utf-8-sig")
    pd.DataFrame(summaries).to_csv(HERE / "molformer_replay_check.csv", index=False, encoding="utf-8-sig")
    provenance = dict(
        assay_holdout="New HLM measurements were excluded from model inputs and from readout reconstruction.",
        outcome_unit="log10 human microsomal intrinsic clearance in uL/min/mg microsomal protein",
        readout="Previously selected alpha; deterministic reconstruction from original training rows with historical code.",
        evaluation_identity_count=len(external), unique_nonisomeric_strings=len(unique),
        training_overlap="Checked in phase one against the fitting input strings of both campaigns.",
        encoder=archive["repository"], checkpoint_revision=archive["revision"], device=str(device),
        torch_version=embed.torch.__version__, transformers_version=embed.transformers.__version__,
        frozen_checkpoint_sha256=model_hashes, aligned_original_embedding_control_rows=len(control),
        max_abs_control_embedding_discrepancy=control_delta,
        input_sha256=embed.digest(frame_path), native_training_tables_sha256={
            s: embed.digest(STUDY / f) for s, f in evaluate.SOURCES.items()},
        historical_alpha_sha256=embed.digest(alpha_path), historical_predictions_sha256=embed.digest(original_path),
        historical_embeddings_sha256=archive["embeddings_sha256"], predictions_sha256=embed.digest(pred_path),
        new_unique_embeddings_sha256_in_memory=hashlib.sha256(new_embeddings.tobytes()).hexdigest(),
        checks=summaries)
    (HERE / "molformer_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print("Generated", len(final), "predictions; max historical difference",
          max(row["max_abs_historical_prediction_discrepancy"] for row in summaries), flush=True)


if __name__ == "__main__":
    main()
