"""Extract public masked-SMILES-model embeddings, without assay labels in encoder input."""
import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_MODULES_CACHE", str(Path(tempfile.gettempdir()) / "jpa_frozen_molformer_modules"))
import torch
import numpy as np
import pandas as pd
import transformers
from rdkit import Chem
from transformers import AutoModel, AutoTokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPO = "ibm-research/MoLFormer-XL-both-10pct"
REVISION = "361063d0ad524ef77cf39b08469f6be770dc550f"
PUBLISHED_WEIGHT_HASH = "0795977fe7192c4acdaf052f0e8464af57bc4bb59211271c5e61aaba2637b9c6"
SNAPSHOT = Path.home() / ".cache/huggingface/hub/models--ibm-research--MoLFormer-XL-both-10pct/snapshots" / REVISION
INPUTS = ["analysis_input.csv", "asap_input.csv"]


def point_pairs():
    df = pd.concat([pd.read_csv(ROOT / path, dtype={"row_id": str}) for path in INPUTS], ignore_index=True)
    return df[df.human_relation.eq("eq") & df.mouse_relation.eq("eq") &
              np.isfinite(df.human_log) & np.isfinite(df.mouse_log)].copy()


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def encode(snapshot, batch_size, device):
    files = ["model.safetensors", "config.json", "modeling_molformer.py", "configuration_molformer.py",
             "tokenizer.json", "tokenizer_config.json"]
    hashes = {filename: digest(snapshot / filename) for filename in files}
    if hashes["model.safetensors"] != PUBLISHED_WEIGHT_HASH:
        raise ValueError("Weight SHA-256 does not match the pinned official model card")
    torch.set_num_threads(2)
    torch.manual_seed(20261129)
    model, info = AutoModel.from_pretrained(str(snapshot), local_files_only=True, trust_remote_code=True,
                                           deterministic_eval=True, output_loading_info=True)
    if info.get("missing_keys") or info.get("mismatched_keys"):
        raise ValueError(f"Missing or mismatched encoder keys: {info}")
    model.eval().requires_grad_(False).to(device)
    tokenizer = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True, trust_remote_code=True)
    pairs = point_pairs()
    contents = sorted(set(pairs.smiles))
    keys = {s: Chem.MolToSmiles(Chem.MolFromSmiles(s), isomericSmiles=False) for s in contents}
    canonical = sorted(set(keys.values()), key=lambda s: (len(s), s))
    array = np.zeros((len(canonical), model.config.hidden_size), dtype=np.float32)
    lengths, unknown_counts = [], []
    with torch.inference_mode():
        for begin in range(0, len(canonical), batch_size):
            texts = canonical[begin:begin+batch_size]
            tokens = tokenizer(texts, return_tensors="pt", padding=True, truncation=False)
            n_tokens = tokens["attention_mask"].sum(1).tolist()
            if max(n_tokens) > model.config.max_position_embeddings:
                raise ValueError("An input exceeds the original pretraining sequence length")
            lengths.extend(n_tokens)
            unknown_counts.extend((tokens.input_ids == tokenizer.unk_token_id).sum(1).tolist())
            pooled = model(**tokens.to(device)).pooler_output
            array[begin:begin+len(texts)] = pooled.float().cpu().numpy()
            if begin % (batch_size*50) == 0:
                print(f"Encoded {begin+len(texts)}/{len(canonical)} canonical structures", flush=True)
    if not np.isfinite(array).all():
        raise ValueError("Non-finite frozen embedding")
    np.save(HERE / "embeddings.npy", array, allow_pickle=False)
    lookup = {s: i for i, s in enumerate(canonical)}
    emb = pd.DataFrame({"smiles":contents, "input_smiles":[keys[s] for s in contents]})
    emb["embedding_id"] = emb.input_smiles.map(lookup)
    emb["tokens"] = emb.embedding_id.map(dict(enumerate(lengths)))
    emb["unknown_tokens"] = emb.embedding_id.map(dict(enumerate(unknown_counts)))
    emb.to_csv(HERE / "embedding_index.csv", index=False)
    manifest = {"repository":REPO, "revision":REVISION, "model_files_sha256":hashes,
                "published_weights_url":f"https://huggingface.co/{REPO}/blob/{REVISION}/model.safetensors",
                "model_card":f"https://huggingface.co/{REPO}/tree/{REVISION}", "papers_doi":"10.1038/s42256-022-00580-7",
                "model_objective":"self-supervised masked language modeling on 10% each of ZINC and PubChem",
                "loaded_class":model.__class__.__name__, "encoder_missing_keys":sorted(info.get("missing_keys", [])),
                "additional_keys":sorted(info.get("unexpected_keys", [])), "trainable_encoder_parameters":0,
                "pooling":"model pooler_output", "input":"RDKit canonical non-isomeric SMILES",
                "embeddings":list(array.shape), "source_smiles":len(contents), "rows":len(pairs),
                "unknown_tokens":sum(unknown_counts), "max_tokens":max(lengths), "batch_size":batch_size,
                "torch":torch.__version__, "transformers":transformers.__version__, "device":str(device),
                "embeddings_sha256":digest(HERE / "embeddings.npy")}
    (HERE / "encoder_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot", type=Path, default=SNAPSHOT)
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    encode(args.snapshot, args.batch, torch.device(args.device))
