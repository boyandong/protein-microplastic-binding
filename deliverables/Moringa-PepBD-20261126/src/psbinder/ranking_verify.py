"""Verify sequence coverage and ranking tables against stored score shards."""

import argparse
import csv
from io import StringIO
from itertools import islice
from pathlib import Path
from zipfile import BadZipFile

from .ranking import FROZEN, MANIFEST
from .ranking_io import (
    COLUMNS, FORMAT_VERSION, KINDS, TOP_COUNT, check_shard_digest, csv_row,
    fasta_records, read_json, require_sha256, sha256, source_labels, windows,
)


def verify(run_dir, proteins, kind, *, checksummed):
    import numpy as np

    completed = read_json(run_dir / f"{kind}_complete.json")
    folder = run_dir / kind
    paths = list(folder.glob("*.npz"))
    if len(paths) != completed["shards"]:
        raise ValueError(f"{kind}: shard count does not match the completion record.")
    if checksummed and sum(1 for _ in folder.glob("*.sha256")) != len(paths):
        raise ValueError(f"{kind}: missing or unexpected shard checksums.")
    if kind == "proteins":
        expected = iter(sorted(proteins, key=lambda seq: (len(seq), seq)))
    else:
        expected = windows(proteins)
    count = 0
    top = []
    for index in range(len(paths)):
        path = folder / f"{index:05d}.npz"
        if checksummed:
            check_shard_digest(path)
        with np.load(path, allow_pickle=False) as shard:
            sequences, scores = shard["seq"], shard["score"]
        if sequences.ndim != 1 or not len(sequences):
            raise ValueError(f"{kind}: invalid sequences in {path.name}.")
        if sequences.tolist() != list(islice(expected, len(sequences))):
            raise ValueError(f"{kind}: FASTA coverage or sequence order differs in {path.name}.")
        if (scores.shape != (len(sequences), 3) or not np.issubdtype(scores.dtype, np.floating)
                or not np.isfinite(scores).all()):
            raise ValueError(f"{kind}: invalid scores in {path.name}.")
        means = scores.astype(np.float64).mean(axis=1)
        chosen = np.lexsort((sequences, means))[:TOP_COUNT]
        top.extend((float(means[i]), str(sequences[i]), scores[i].tolist()) for i in chosen)
        top = sorted(top, key=lambda row: (row[0], row[1]))[:TOP_COUNT]
        count += len(sequences)
    if next(expected, None) is not None or count != completed["unique_scored"]:
        raise ValueError(f"{kind}: incomplete sequence coverage.")
    if len(top) != completed["top_count"]:
        raise ValueError(f"{kind}: top count differs from the completion record.")
    origins = source_labels(proteins, [sequence for _, sequence, _ in top], kind)
    expected_csv = StringIO(newline="")
    writer = csv.writer(expected_csv)
    writer.writerow(COLUMNS)
    for rank, (mean, sequence, scores) in enumerate(top, 1):
        writer.writerow(csv_row(rank, sequence, mean, scores, origins[sequence]))
    table = run_dir / f"{kind}_top30.csv"
    if checksummed:
        require_sha256(table, completed["csv_sha256"])
    with table.open(encoding="utf-8-sig", newline="") as stream:
        if stream.read() != expected_csv.getvalue():
            raise ValueError(f"{kind}: ranking CSV does not match the score shards.")
    print(f"PASS {kind}: {count:,} unique sequences and {len(top)} ranked rows")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fasta", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--kind", choices=(*KINDS, "both"), default="both")
    args = parser.parse_args(argv)
    try:
        manifest = read_json(args.run_dir / "manifest.json")
        source_digest = sha256(args.fasta)
        if manifest["format_version"] not in (1, FORMAT_VERSION) or source_digest != manifest["input_sha256"]:
            raise ValueError("The manifest format or FASTA hash does not match this run.")
        require_sha256(MANIFEST, manifest["model_manifest_sha256"])
        frozen = read_json(MANIFEST)
        if ((manifest["model_id"], manifest["encoder_revision"], manifest["material"], manifest["seeds"])
                != (frozen["model_id"], frozen["revision"], "PS", frozen["seeds"])):
            raise ValueError("Run metadata does not match the frozen PS model.")
        for name, digest in frozen["copied_files"].items():
            require_sha256(FROZEN / name, digest)
        proteins = fasta_records(args.fasta)
        if sha256(args.fasta) != source_digest:
            raise ValueError("The FASTA changed during parsing.")
        if (len(proteins) != manifest["unique_proteins"]
                or sum(map(len, proteins.values())) != manifest["fasta_entries"]):
            raise ValueError("FASTA counts do not match the manifest.")
        for kind in KINDS if args.kind == "both" else (args.kind,):
            verify(args.run_dir, proteins, kind, checksummed=manifest["format_version"] == FORMAT_VERSION)
        if manifest["format_version"] == 1:
            print("Format 1 has no stored shard or CSV checksums. Coverage and ranking tables were checked.")
    except ImportError:
        parser.error('Install the verification dependencies with python -m pip install ".[verify]".')
    except (OSError, KeyError, ValueError, BadZipFile) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
