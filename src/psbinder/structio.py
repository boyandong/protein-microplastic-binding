"""Structure acquisition and PDB parsing.

The model is offline-first. Coordinates are used when they are already present
in the workspace; fetching from a public database happens only when the caller
explicitly asks for it.
"""

from __future__ import annotations

import math
from pathlib import Path

from .geometry import THREE_TO_ONE, VDW_RADII
from .models import Atom, Residue, StructureSource

HYDROGEN_LIKE = {"H", "D"}


def _element_from_record(line: str) -> str:
    element = line[76:78].strip().upper()
    if element:
        return element
    name = line[12:16].strip()
    stripped = "".join(character for character in name if character.isalpha())
    return stripped[:1].upper() if stripped else ""


def parse_pdb(path: str | Path, chain_id: str | None = None) -> tuple[list[Residue], StructureSource]:
    """Parse the first model of a PDB file into residues with vdW radii.

    Only the first NMR model / first biological assembly copy is used; extra
    models are ignored and reported through ``StructureSource.note``.
    """
    source_path = Path(path)
    text = source_path.read_text(encoding="utf-8", errors="replace")
    header_method = ""
    resolution: float | None = None
    title = ""
    models_seen = 0
    residues: list[Residue] = []
    current_chain: str | None = None
    seen_altloc: set[tuple[str, int, str]] = set()
    residue_lookup: dict[tuple[str, int], Residue] = {}

    for raw_line in text.splitlines():
        record = raw_line[:6].strip()
        if record == "TITLE":
            title += " " + raw_line[10:].strip()
        elif record == "EXPDTA":
            header_method = raw_line[10:].strip()
        elif record == "REMARK" and "RESOLUTION." in raw_line and "ANGSTROM" in raw_line:
            for token in raw_line.replace(";", " ").split():
                try:
                    value = float(token)
                except ValueError:
                    continue
                if 0.1 <= value <= 9.0 and resolution is None:
                    resolution = value
        elif record == "MODEL":
            models_seen += 1
            if models_seen > 1:
                break
        elif record == "ATOM":
            element = _element_from_record(raw_line)
            if element in HYDROGEN_LIKE:
                continue
            this_chain = raw_line[21].strip() or "A"
            if current_chain is None:
                current_chain = this_chain
            if chain_id is not None:
                if this_chain != chain_id:
                    continue
            elif this_chain != current_chain:
                # First chain only: a different chain would break residue indexing.
                continue
            residue_name = raw_line[17:20].strip().upper()
            if residue_name not in THREE_TO_ONE:
                continue
            altloc = raw_line[16].strip()
            try:
                residue_number = int(raw_line[22:26])
                x = float(raw_line[30:38])
                y = float(raw_line[38:46])
                z = float(raw_line[46:54])
                b_factor = float(raw_line[60:66]) if raw_line[60:66].strip() else 0.0
            except ValueError:
                continue
            atom_name = raw_line[12:16].strip()
            if altloc not in ("", "A"):
                continue
            alt_key = (this_chain, residue_number, atom_name)
            if alt_key in seen_altloc:
                continue
            seen_altloc.add(alt_key)
            key = (this_chain, residue_number)
            residue = residue_lookup.get(key)
            if residue is None:
                residue = Residue(
                    index=len(residues) + 1,
                    residue_number=residue_number,
                    name=residue_name,
                    one_letter=THREE_TO_ONE[residue_name],
                    chain_id=this_chain,
                )
                residue_lookup[key] = residue
                residues.append(residue)
            residue.atoms.append(
                Atom(
                    serial=int(raw_line[6:11]) if raw_line[6:11].strip().isdigit() else 0,
                    name=atom_name,
                    residue_name=residue_name,
                    chain_id=this_chain,
                    residue_number=residue_number,
                    element=element,
                    x=x,
                    y=y,
                    z=z,
                    b_factor=b_factor,
                    radius=VDW_RADII.get(element, 1.70),
                )
            )

    if not residues:
        raise ValueError(f"No usable ATOM records found in {source_path}")

    residues[0].is_n_terminal = True
    residues[-1].is_c_terminal = True

    note_parts = []
    if models_seen > 1:
        note_parts.append("only the first MODEL was used")
    if title.strip():
        note_parts.append(title.strip()[:120])
    if chain_id is None and len({residue.chain_id for residue in residues}) > 0:
        note_parts.append(f"chain {residues[0].chain_id}")

    source = StructureSource(
        kind="experimental",
        identifier=source_path.stem,
        path=str(source_path),
        method=header_method or "PDB (method not stated in file)",
        resolution_a=resolution,
        chain_id=residues[0].chain_id,
        n_residues=len(residues),
        note="; ".join(note_parts),
    )
    return residues, source


def discover_structure(protein_id: str, uniprot_id: str, directory: str | Path | None) -> Path | None:
    """Find a local structure file already present in the workspace."""
    if not directory:
        return None
    root = Path(directory)
    if not root.is_dir():
        return None
    candidates: list[str] = []
    for token in (protein_id, uniprot_id):
        cleaned = (token or "").strip()
        if not cleaned:
            continue
        candidates.extend([
            f"{cleaned}.pdb", f"{cleaned}.cif", f"{cleaned}.ent",
            f"AF-{cleaned}-F1.pdb", f"AF-{cleaned}-F1-model_v4.pdb",
            f"AF-{cleaned}-F1-model_v5.pdb", f"AF-{cleaned}-F1-model_v6.pdb",
        ])
    for name in candidates:
        path = root / name
        if path.is_file():
            return path
    lowered = {path.name.lower(): path for path in root.iterdir() if path.is_file()}
    for name in candidates:
        match = lowered.get(name.lower())
        if match is not None:
            return match
    return None


def fetch_structure(
    protein_id: str,
    uniprot_id: str,
    destination: str | Path,
    timeout_s: float = 60.0,
) -> Path | None:
    """Explicitly download a structure from RCSB or AlphaFold DB.

    The caller must ask for this. Retrieval order follows the V0.2 rule:
    experimental structure first, predicted structure second.
    """
    import urllib.error
    import urllib.request

    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    attempts: list[tuple[str, str]] = []
    if uniprot_id:
        attempts.append(("AF", f"https://alphafold.ebi.ac.uk/files/AF-{uniprot_id}-F1-model_v6.pdb"))
    for token in (protein_id, uniprot_id):
        cleaned = (token or "").strip()
        if cleaned and len(cleaned) == 4 and cleaned.isalnum():
            attempts.append(("RCSB", f"https://files.rcsb.org/download/{cleaned.upper()}.pdb"))
    for tag, url in attempts:
        target = destination / f"{tag}_{Path(url).name}"
        if target.is_file() and target.stat().st_size > 0:
            return target
        try:
            with urllib.request.urlopen(url, timeout=timeout_s) as response:  # noqa: S310 - explicit user request
                payload = response.read()
        except (urllib.error.URLError, OSError, ValueError):
            continue
        if not payload:
            continue
        target.write_bytes(payload)
        return target
    return None


def sequence_from_residues(residues: list[Residue]) -> str:
    return "".join(residue.one_letter for residue in residues)


def radius_of_gyration(residues: list[Residue]) -> float:
    coords = [atom.coord for residue in residues for atom in residue.atoms]
    if not coords:
        return 0.0
    count = len(coords)
    centre = (
        sum(coord[0] for coord in coords) / count,
        sum(coord[1] for coord in coords) / count,
        sum(coord[2] for coord in coords) / count,
    )
    squared = sum(
        (coord[0] - centre[0]) ** 2 + (coord[1] - centre[1]) ** 2 + (coord[2] - centre[2]) ** 2
        for coord in coords
    )
    return math.sqrt(squared / count)


def max_dimension(residues: list[Residue]) -> float:
    coords = [atom.coord for residue in residues for atom in residue.atoms]
    if not coords:
        return 0.0
    best = 0.0
    # Deterministic downsample keeps this O(n^2) block bounded for large chains.
    step = max(1, len(coords) // 600)
    sampled = coords[::step]
    for index, first in enumerate(sampled):
        for second in sampled[index + 1:]:
            distance = (
                (first[0] - second[0]) ** 2
                + (first[1] - second[1]) ** 2
                + (first[2] - second[2]) ** 2
            )
            if distance > best:
                best = distance
    return math.sqrt(best)
