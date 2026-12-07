"""Extract and cache sequence biophysics, RDKit SMILES features, ESM-2 35M embeddings, and QMAP splits."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

MVP_DIR = Path(__file__).resolve().parent
REPO_ROOT = MVP_DIR.parent
sys.path.insert(0, str(MVP_DIR))

from features import extract_rdkit_features, extract_sequence_physics  # noqa: E402
from qmap import DBAASPDataset, QMAPBenchmark  # noqa: E402

TASKS = ["Escherichia coli", "Staphylococcus aureus", "Pseudomonas aeruginosa", "hc50"]
ESM_SNAPSHOT = (
    REPO_ROOT
    / "cache"
    / "huggingface"
    / "hub"
    / "models--facebook--esm2_t12_35M_UR50D"
    / "snapshots"
    / "6fbf070e65b0b7291e7bbcd451118c216cff79d8"
)


def compute_esm_embeddings(sequences: list[str], batch_size: int = 64) -> np.ndarray:
    tok = AutoTokenizer.from_pretrained(ESM_SNAPSHOT, local_files_only=True)
    model = AutoModel.from_pretrained(ESM_SNAPSHOT, local_files_only=True, add_pooling_layer=False)
    model.eval().requires_grad_(False)
    torch.set_num_threads(8)

    upper_seqs = [s.upper() for s in sequences]
    order = sorted(range(len(upper_seqs)), key=lambda i: len(upper_seqs[i]))
    out_arr = np.zeros((len(upper_seqs), 480), dtype=np.float32)

    t0 = time.monotonic()
    with torch.inference_mode():
        for off in range(0, len(order), batch_size):
            idx = order[off : off + batch_size]
            batch = [upper_seqs[i] for i in idx]
            inp = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=1024)
            hidden = model(**inp).last_hidden_state
            attn = inp["attention_mask"].bool()
            for j, orig_i in enumerate(idx):
                tokens_valid = hidden[j][attn[j]]
                # Exclude CLS (index 0) and EOS (index -1)
                residue_vecs = tokens_valid[1:-1] if tokens_valid.shape[0] > 2 else tokens_valid
                out_arr[orig_i] = residue_vecs.mean(dim=0).cpu().numpy()
            if (off // batch_size + 1) % 50 == 0:
                print(f"ESM encoded {off + len(idx)}/{len(order)} ({time.monotonic() - t0:.1f}s)", flush=True)
    return out_arr


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", nargs="+", type=int, default=[0, 1, 2])
    args = parser.parse_args()

    cache_dir = MVP_DIR / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_npz = cache_dir / "qmap_amp_features.npz"

    ds = DBAASPDataset()
    n = len(ds)
    print(f"Loaded DBAASPDataset: {n} samples", flush=True)

    # 1. Sequence + modification biophysics
    t0 = time.monotonic()
    seq_feats = []
    seq_names: list[str] = []
    for sample in ds:
        vec, seq_names = extract_sequence_physics(sample)
        seq_feats.append(vec)
    X_seq_phys = np.vstack(seq_feats).astype(np.float32)
    print(f"Sequence biophysics shape={X_seq_phys.shape} in {time.monotonic() - t0:.1f}s", flush=True)

    # 2. RDKit chemical graph descriptors + fingerprints
    t0 = time.monotonic()
    X_rdkit, rdkit_names = extract_rdkit_features(ds.smiles, fp_bits=128)
    print(f"RDKit chemical shape={X_rdkit.shape} (smiles={int(X_rdkit[:, 0].sum())}) in {time.monotonic() - t0:.1f}s", flush=True)

    # 3. Frozen ESM-2 35M mean residue embeddings
    t0 = time.monotonic()
    X_esm35m = compute_esm_embeddings(ds.sequences, batch_size=64)
    print(f"ESM-2 35M shape={X_esm35m.shape} in {time.monotonic() - t0:.1f}s", flush=True)

    # 4. Targets & subset metadata
    ids = np.array(ds.ids, dtype=np.int64)
    id_to_idx = {int(pid): i for i, pid in enumerate(ids)}
    y_log10 = np.full((n, len(TASKS)), np.nan, dtype=np.float32)
    canonical_set = set("ACDEFGHIKLMNPQRSTVWY")
    is_canonical_linear_unmod = np.zeros(n, dtype=bool)

    for i, s in enumerate(ds):
        for t_idx, t_name in enumerate(TASKS):
            if t_name == "hc50":
                val = s.hc50.consensus if s.hc50 is not None else float("nan")
            else:
                val = s.targets[t_name].consensus if t_name in s.targets else float("nan")
            if val is not None and np.isfinite(val) and val > 0:
                y_log10[i, t_idx] = np.log10(val)
        is_canonical_linear_unmod[i] = (
            set(s.sequence) <= canonical_set
            and all(c.isupper() for c in s.sequence)
            and s.nterminal is None
            and s.cterminal is None
            and len(s.bonds) == 0
        )

    # 5. Precompute QMAP homology-isolated train masks & test indices
    split_meta = {}
    train_masks = {}
    test_indices = {}
    for sp in args.splits:
        t0 = time.monotonic()
        bm = QMAPBenchmark(sp)
        tmask = bm.get_train_mask(ds.sequences, show_progress=False)
        tidx = np.array([id_to_idx[int(pid)] for pid in bm.ids], dtype=np.int64)
        # Ensure zero overlap between train_mask and test_indices
        tmask[tidx] = False
        train_masks[f"train_mask_{sp}"] = tmask
        test_indices[f"test_idx_{sp}"] = tidx
        split_meta[str(sp)] = {"n_train_pool": int(tmask.sum()), "n_test": int(len(tidx))}
        print(f"Split {sp}: train_pool={int(tmask.sum())}, test={len(tidx)} ({time.monotonic() - t0:.1f}s)", flush=True)

    np.savez_compressed(
        out_npz,
        ids=ids,
        X_seq_phys=X_seq_phys,
        X_rdkit=X_rdkit,
        X_esm35m=X_esm35m,
        y_log10=y_log10,
        is_canonical_linear_unmod=is_canonical_linear_unmod,
        seq_names=np.array(seq_names),
        rdkit_names=np.array(rdkit_names),
        tasks=np.array(TASKS),
        **train_masks,
        **test_indices,
    )
    (cache_dir / "prepare_summary.json").write_text(
        json.dumps(
            {
                "n_samples": n,
                "tasks": TASKS,
                "n_canonical_linear_unmod": int(is_canonical_linear_unmod.sum()),
                "n_has_smiles": int(X_rdkit[:, 0].sum()),
                "splits": split_meta,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved cache to {out_npz}", flush=True)


if __name__ == "__main__":
    main()
