"""Rank whole proteins and unique isolated 12-mers for polystyrene."""

import argparse
import csv
from importlib.metadata import version
from itertools import islice
from pathlib import Path, PureWindowsPath
import platform
from zipfile import BadZipFile

from .ranking_io import (
    COLUMNS, FORMAT_VERSION, KINDS, TOP_COUNT, check_shard_digest, csv_row,
    fasta_records, read_json, require_sha256, sha256, shard_digest_path,
    source_labels, windows, write_json,
)

FROZEN = Path(__file__).with_name("frozen")
MANIFEST = FROZEN / "manifest.json"


class Scorer:
    def __init__(self, encoder_dir, device):
        import numpy as np
        import torch
        from safetensors.torch import load_file
        from transformers import AutoModel, AutoTokenizer

        manifest = read_json(MANIFEST)
        for name, expected in manifest["copied_files"].items():
            require_sha256(FROZEN / name, expected)
        encoder_files = {PureWindowsPath(name).name: digest for name, digest in manifest["encoder_files"].items()}
        if {entry.name for entry in encoder_dir.iterdir() if entry.name != ".cache"} - encoder_files.keys():
            raise ValueError("Use a separate encoder directory with only the five frozen ESM files.")
        for name, expected in encoder_files.items():
            require_sha256(encoder_dir / name, expected)

        from .frozen.model_source_snapshot import InteractionHead

        self.np = np
        self.torch = torch
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable. Use --device cpu or a CUDA-enabled PyTorch installation.")
        self.device = torch.device(device)
        torch.set_num_threads(4)
        torch.set_float32_matmul_precision("high" if device == "cuda" else "highest")
        self.tokenizer = AutoTokenizer.from_pretrained(
            encoder_dir, local_files_only=True, trust_remote_code=False,
        )
        encoder, loading = AutoModel.from_pretrained(
            encoder_dir, local_files_only=True, trust_remote_code=False,
            use_safetensors=True, add_pooling_layer=False, output_loading_info=True,
        )
        unexpected = [key for key in loading.get("unexpected_keys", ()) if not key.startswith("lm_head.")]
        if unexpected or any(loading.get(field) for field in ("missing_keys", "mismatched_keys", "error_msgs")):
            raise ValueError("The frozen ESM backbone did not load with its expected parameters.")
        self.encoder = encoder.eval().to(self.device)
        self.heads = []
        for seed in manifest["seeds"]:
            head = InteractionHead(material_dim=16).eval()
            head.load_state_dict(load_file(FROZEN / f"n100000_seed{seed}.safetensors"))
            self.heads.append(head.to(self.device))
        with np.load(FROZEN / "normalisation.npz", allow_pickle=False) as scale:
            self.mean = torch.tensor(scale["feature_mean"], device=self.device)
            self.std = torch.tensor(scale["feature_std"], device=self.device)
        self.material = manifest["PS_index"]
        self.metadata = {
            "model_id": manifest["model_id"],
            "model_manifest_sha256": sha256(MANIFEST),
            "encoder_revision": manifest["revision"],
            "material": "PS",
            "seeds": manifest["seeds"],
            "device": device,
            "runtime": {
                "python": platform.python_version(),
                "os": platform.system(),
                "machine": platform.machine(),
                "cuda_build": torch.version.cuda,
                "cuda_device": torch.cuda.get_device_name(self.device) if device == "cuda" else None,
            },
            "matmul_precision": torch.get_float32_matmul_precision(),
            "dependencies": {
                name: version(name) for name in ("numpy", "torch", "transformers", "safetensors", "tokenizers")
            },
        }

    def score(self, sequences):
        torch = self.torch
        with torch.inference_mode():
            batch = self.tokenizer(
                sequences, padding=True, return_tensors="pt", return_special_tokens_mask=True,
            )
            special = batch.pop("special_tokens_mask").to(self.device).bool()
            batch = {key: value.to(self.device) for key, value in batch.items()}
            mask = batch["attention_mask"].bool() & ~special
            counts = mask.sum(1, keepdim=True)
            if counts.flatten().tolist() != list(map(len, sequences)):
                raise ValueError("Encoder token counts do not match sequence lengths.")
            hidden = self.encoder(**batch).last_hidden_state
            features = (hidden * mask.unsqueeze(-1)).sum(1) / counts
            features = ((features - self.mean) / self.std).unsqueeze(1)
            material = torch.full((len(sequences),), self.material, device=self.device, dtype=torch.long)
            scores = torch.stack([head(features, material) for head in self.heads], dim=1).cpu().numpy()
        if not self.np.isfinite(scores).all():
            raise ValueError("The model produced non-finite scores.")
        return scores


def batches(sequences, kind):
    if kind == "peptides":
        while batch := list(islice(sequences, 512)):
            yield batch
        return
    pending = []
    for sequence in sequences:
        length = len(sequence) + 2
        if pending and (len(pending) >= 128 or (len(pending) + 1) * length**2 > 2_000_000):
            yield pending
            pending = []
        pending.append(sequence)
    if pending:
        yield pending


def rank_arm(scorer, proteins, kind, run_dir):
    np = scorer.np
    sequences = iter(sorted(proteins, key=lambda seq: (len(seq), seq))) if kind == "proteins" else windows(proteins)
    folder = run_dir / kind
    folder.mkdir(exist_ok=True)
    top = []
    count = 0
    shard_count = 0
    iterator = batches(sequences, kind)
    for index, group in enumerate(iter(lambda: list(islice(iterator, 32)), [])):
        path = folder / f"{index:05d}.npz"
        digest_path = shard_digest_path(path)
        current = [sequence for batch in group for sequence in batch]
        if digest_path.exists():
            check_shard_digest(path)
            with np.load(path, allow_pickle=False) as previous:
                if previous["seq"].tolist() != current:
                    raise ValueError(f"Input sequences differ from existing shard {path.name}.")
                scores = previous["score"]
            if (scores.shape != (len(current), 3) or not np.issubdtype(scores.dtype, np.floating)
                    or not np.isfinite(scores).all()):
                raise ValueError(f"Invalid scores in existing shard {path.name}.")
        else:
            scores = np.concatenate([scorer.score(batch) for batch in group])
            temporary = path.with_suffix(".partial")
            with temporary.open("wb") as stream:
                np.savez_compressed(stream, seq=np.asarray(current), score=scores)
            temporary.replace(path)
            temporary_digest = digest_path.with_suffix(".sha256.partial")
            temporary_digest.write_text(sha256(path) + "\n", encoding="ascii")
            temporary_digest.replace(digest_path)

        means = scores.astype(np.float64).mean(axis=1)
        threshold = np.sort(means)[min(TOP_COUNT, len(means)) - 1]
        contenders = np.flatnonzero(means <= threshold)
        top = sorted(top + [(float(means[i]), current[i], scores[i].tolist()) for i in contenders])[:TOP_COUNT]
        count += len(current)
        shard_count += 1
        if index % 5 == 0:
            print(f"{kind}: {count:,} scored", flush=True)

    if any(sum(1 for _ in folder.glob(pattern)) != shard_count for pattern in ("*.npz", "*.sha256")):
        raise ValueError(f"Unexpected score shards in {folder.name}/.")
    labels = source_labels(proteins, [sequence for _, sequence, _ in top], kind)
    table = run_dir / f"{kind}_top30.csv"
    temporary = table.with_suffix(".partial")
    with temporary.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(COLUMNS)
        for rank, (mean, sequence, scores) in enumerate(top, 1):
            writer.writerow(csv_row(rank, sequence, mean, scores, labels[sequence]))
    temporary.replace(table)
    write_json(run_dir / f"{kind}_complete.json", {
        "unique_scored": count, "shards": shard_count, "top_count": len(top), "csv_sha256": sha256(table),
    })
    print(f"{kind}: complete, {count:,} scored", flush=True)


def run(args):
    source_digest = sha256(args.fasta)
    proteins = fasta_records(args.fasta)
    if sha256(args.fasta) != source_digest:
        raise ValueError("The FASTA changed during parsing.")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    lock = args.out_dir / ".ranking.lock"
    try:
        lock.touch(exist_ok=False)
    except FileExistsError as exc:
        raise ValueError("The output directory is locked by a ranking process.") from exc
    try:
        path = args.out_dir / "manifest.json"
        if not path.exists() and any(item not in {lock, path.with_suffix(".tmp")} for item in args.out_dir.iterdir()):
            raise ValueError("Choose an empty directory for a new run.")
        scorer = Scorer(args.encoder_dir, args.device)
        metadata = {
            "format_version": FORMAT_VERSION,
            "package_version": version("moringa-ps-binder"),
            "input_sha256": source_digest,
            "fasta_entries": sum(map(len, proteins.values())),
            "unique_proteins": len(proteins),
            **scorer.metadata,
        }
        if path.exists():
            if read_json(path) != metadata:
                raise ValueError("The input, model or runtime differs from the existing run. Choose a new output directory.")
        else:
            write_json(path, metadata)
        for kind in KINDS if args.kind == "both" else (args.kind,):
            completion = args.out_dir / f"{kind}_complete.json"
            if not completion.exists():
                rank_arm(scorer, proteins, kind, args.out_dir)
            else:
                completed = read_json(completion)
                folder = args.out_dir / kind
                if not folder.is_dir() or any(
                    sum(1 for _ in folder.glob(pattern)) != completed["shards"] for pattern in ("*.npz", "*.sha256")
                ):
                    raise ValueError(f"{kind}: missing or unexpected completed score shards.")
                require_sha256(args.out_dir / f"{kind}_top30.csv", completed["csv_sha256"])
                print(f"{kind}: already complete. Use psbinder-verify to verify score shards.")
    finally:
        lock.unlink()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fasta", type=Path, required=True)
    parser.add_argument("--encoder-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--kind", choices=(*KINDS, "both"), default="both")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args(argv)
    try:
        run(args)
    except ImportError as exc:
        parser.error(f"Install the inference dependencies with python -m pip install \".[inference]\". {exc}")
    except (OSError, ValueError, RuntimeError, KeyError, BadZipFile) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
