"""Solvent exposure from 3D coordinates.

V0.2 replaces "count the aromatic residues in the sequence" with "measure how
much of each aromatic/hydrophobic residue is actually solvent accessible and
where those residues sit on the surface".

The SASA implementation is Shrake-Rupley numerical integration with a
deterministic Fibonacci point set, so results are reproducible across machines.
"""

from __future__ import annotations

import math
from collections import Counter

from .geometry import (
    ACIDIC,
    APOLAR,
    AROMATIC,
    BASIC,
    HBOND,
    HYDROPHOBIC,
    MAX_ASA,
    mean,
    residue_charge,
    safe_ratio,
)
from .models import AtomCharge, ExposureAnalysis, Residue, StructureSource, SurfacePatch

WATER_RADIUS_A = 1.40
DEFAULT_POINTS = 92
BURIED_RELATIVE_ACCESSIBILITY = 0.25
PATCH_LINK_DISTANCE_A = 6.0        # generic surface-region connectivity
CONTACT_LINK_DISTANCE_A = 4.5      # connectivity used for apolar contact clusters
AROMATIC_EXPOSED_THRESHOLD = 0.20


def fibonacci_sphere(point_count: int) -> list[tuple[float, float, float]]:
    points: list[tuple[float, float, float]] = []
    golden_angle = math.pi * (3.0 - math.sqrt(5.0))
    for index in range(point_count):
        y = 1.0 - 2.0 * (index + 0.5) / point_count
        radius = math.sqrt(max(0.0, 1.0 - y * y))
        theta = golden_angle * index
        points.append((math.cos(theta) * radius, y, math.sin(theta) * radius))
    return points


def _cell_key(coord: tuple[float, float, float], cell: float) -> tuple[int, int, int]:
    return (
        int(math.floor(coord[0] / cell)),
        int(math.floor(coord[1] / cell)),
        int(math.floor(coord[2] / cell)),
    )


def shrake_rupley(residues: list[Residue], point_count: int = DEFAULT_POINTS) -> None:
    """Annotate every atom with its accessible area, in place."""
    atoms = [atom for residue in residues for atom in residue.atoms]
    if not atoms:
        return
    max_radius = max(atom.radius for atom in atoms) + WATER_RADIUS_A
    cell = 2.0 * max_radius
    grid: dict[tuple[int, int, int], list[int]] = {}
    for index, atom in enumerate(atoms):
        grid.setdefault(_cell_key(atom.coord, cell), []).append(index)

    offsets = [
        (dx, dy, dz)
        for dx in (-1, 0, 1)
        for dy in (-1, 0, 1)
        for dz in (-1, 0, 1)
    ]
    points = fibonacci_sphere(point_count)

    for index, atom in enumerate(atoms):
        probe_radius = atom.radius + WATER_RADIUS_A
        neighbours: list[int] = []
        base = _cell_key(atom.coord, cell)
        for dx, dy, dz in offsets:
            neighbours.extend(grid.get((base[0] + dx, base[1] + dy, base[2] + dz), ()))
        accessible_points = 0
        for px, py, pz in points:
            test_x = atom.x + px * probe_radius
            test_y = atom.y + py * probe_radius
            test_z = atom.z + pz * probe_radius
            buried = False
            for other_index in neighbours:
                if other_index == index:
                    continue
                other = atoms[other_index]
                other_radius = other.radius + WATER_RADIUS_A
                dx = test_x - other.x
                dy = test_y - other.y
                dz = test_z - other.z
                if dx * dx + dy * dy + dz * dz < other_radius * other_radius:
                    buried = True
                    break
            if not buried:
                accessible_points += 1
        fraction_accessible = accessible_points / point_count
        atom.exposure = fraction_accessible
        atom.accessible_area = 4.0 * math.pi * probe_radius * probe_radius * fraction_accessible

    for residue in residues:
        residue.accessible_area = sum(atom.accessible_area for atom in residue.atoms)
        reference = MAX_ASA.get(residue.one_letter, 200.0)
        residue.relative_accessibility = residue.accessible_area / reference


def assign_charges(residues: list[Residue], ph: float) -> list[AtomCharge]:
    """Place one charge per ionisable group, using the terminal heavy atom."""
    charges: list[AtomCharge] = []
    for residue in residues:
        value = residue_charge(
            residue.one_letter,
            ph,
            is_n_terminal=residue.is_n_terminal,
            is_c_terminal=residue.is_c_terminal,
        )
        residue.charge = value
        if abs(value) < 1e-6:
            continue
        side_atom = {
            "K": "NZ", "R": "CZ", "H": "NE2", "D": "CG", "E": "CD", "C": "SG", "Y": "OH",
        }.get(residue.one_letter)
        anchor = None
        if side_atom:
            anchor = next((atom for atom in residue.atoms if atom.name == side_atom), None)
        if anchor is None:
            anchor = next((atom for atom in residue.atoms if atom.name == "CA"), None)
        if anchor is None:
            anchor = residue.atoms[0]
        charges.append(
            AtomCharge(
                residue_index=residue.index,
                residue=residue.one_letter,
                atom_name=anchor.name,
                coord=anchor.coord,
                charge=value,
                exposed=anchor.exposure > 0.02 or residue.relative_accessibility >= BURIED_RELATIVE_ACCESSIBILITY,
            )
        )
    return charges


def _exposed_residues(residues: list[Residue], threshold: float) -> list[Residue]:
    return [residue for residue in residues if residue.relative_accessibility >= threshold]


def find_patches(
    residues: list[Residue],
    charges: list[AtomCharge],
    threshold: float = BURIED_RELATIVE_ACCESSIBILITY,
    link_distance: float = PATCH_LINK_DISTANCE_A,
    residue_filter: set[str] | None = None,
) -> list[SurfacePatch]:
    """Cluster spatially adjacent exposed residues into surface regions.

    Connectivity is defined in 3D (minimum heavy-atom distance), not in
    sequence space: this is the V0.2 replacement for the linear 9-aa window.
    On a small globular protein a 6 A link distance merges almost the whole
    surface into one region, so apolar *contact* patches are found separately
    with a tighter link distance and a residue filter.
    """
    exposed = [
        residue
        for residue in _exposed_residues(residues, threshold)
        if residue_filter is None or residue.one_letter in residue_filter
    ]
    if not exposed:
        return []
    exposed_by_index = {residue.index: residue for residue in exposed}
    coordinates = {residue.index: [atom.coord for atom in residue.atoms] for residue in exposed}

    parent = {index: index for index in exposed_by_index}

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(first: int, second: int) -> None:
        root_first, root_second = find(first), find(second)
        if root_first != root_second:
            parent[max(root_first, root_second)] = min(root_first, root_second)

    limit_squared = link_distance * link_distance
    ordered = sorted(exposed_by_index)
    for position, first_index in enumerate(ordered):
        first_coords = coordinates[first_index]
        for second_index in ordered[position + 1:]:
            # Chain-order pruning: a real spatial contact cannot be far in index
            # for the compact proteins this tool targets, but we do not prune by
            # sequence at all - only by a cheap bounding-box pre-check.
            best = math.inf
            for first in first_coords:
                for second in coordinates[second_index]:
                    distance = (
                        (first[0] - second[0]) ** 2
                        + (first[1] - second[1]) ** 2
                        + (first[2] - second[2]) ** 2
                    )
                    if distance < best:
                        best = distance
                        if best < limit_squared:
                            break
                if best < limit_squared:
                    break
            if best < limit_squared:
                union(first_index, second_index)

    groups: dict[int, list[int]] = {}
    for index in ordered:
        groups.setdefault(find(index), []).append(index)

    charge_by_residue = {charge.residue_index: charge.charge for charge in charges}
    patches: list[SurfacePatch] = []
    for patch_id, members in enumerate(sorted(groups.values(), key=lambda item: item[0]), start=1):
        member_residues = [exposed_by_index[index] for index in members]
        total_area = sum(residue.accessible_area for residue in member_residues)
        hydrophobic_area = sum(
            residue.accessible_area for residue in member_residues if residue.one_letter in HYDROPHOBIC
        )
        aromatic_area = sum(
            residue.accessible_area for residue in member_residues if residue.one_letter in AROMATIC
        )
        polar_area = sum(
            residue.accessible_area for residue in member_residues if residue.one_letter in HBOND
        )
        positive = sum(max(0.0, charge_by_residue.get(index, 0.0)) for index in members)
        negative = sum(min(0.0, charge_by_residue.get(index, 0.0)) for index in members)
        centres = [
            (atom.x, atom.y, atom.z)
            for index in members
            for atom in exposed_by_index[index].atoms
            if atom.name == "CA"
        ] or [atom.coord for index in members for atom in exposed_by_index[index].atoms[:1]]
        centre = (
            mean(coord[0] for coord in centres),
            mean(coord[1] for coord in centres),
            mean(coord[2] for coord in centres),
        )
        contact_area = hydrophobic_area + aromatic_area
        patches.append(
            SurfacePatch(
                patch_id=patch_id,
                residue_indices=list(members),
                sequence_positions=[exposed_by_index[index].index for index in members],
                residues="".join(exposed_by_index[index].one_letter for index in members),
                center=centre,
                total_accessible_area=total_area,
                hydrophobic_area=hydrophobic_area,
                aromatic_area=aromatic_area,
                polar_area=polar_area,
                positive_charge=positive,
                negative_charge=negative,
                contact_score=safe_ratio(contact_area, total_area),
                aromatic_residues=sum(
                    1 for index in members if exposed_by_index[index].one_letter in AROMATIC
                ),
                n_residues=len(members),
            )
        )
    patches.sort(key=lambda patch: (-patch.contact_score, -patch.total_accessible_area, patch.patch_id))
    return patches


def residues_in_model_span(residues: list[Residue], start: int | None, end: int | None) -> list[Residue]:
    """Restrict a modelled chain to an inclusive 1-based residue-number span.

    Used when the retrieved structure covers only part of the query sequence:
    exposure must be computed over the matched region only, because SASA of a
    truncated model does not describe the full protein. The caller is
    responsible for reporting the uncovered fraction.
    """
    if start is None or end is None or end <= start:
        return list(residues)
    subset = [residue for residue in residues if start <= residue.residue_number <= end]
    return subset or list(residues)


def analyse_region_exposure(
    residues: list[Residue],
    source: StructureSource,
    ph: float,
    region_start: int | None = None,
    region_end: int | None = None,
    sequence: str = "",
    point_count: int = DEFAULT_POINTS,
) -> ExposureAnalysis:
    """Analyse exposure over a residue-number span of the modelled chain."""
    subset = residues_in_model_span(residues, region_start, region_end)
    renumbered: list[Residue] = []
    for offset, residue in enumerate(subset, start=1):
        residue.index = offset
        renumbered.append(residue)
    if renumbered:
        for residue in renumbered:
            residue.is_n_terminal = False
            residue.is_c_terminal = False
        renumbered[0].is_n_terminal = True
        renumbered[-1].is_c_terminal = True
    analysis = analyse_exposure(renumbered, source, ph, sequence=sequence, point_count=point_count)
    if region_start is not None and region_end is not None and len(subset) < len(residues):
        analysis.warnings.append(
            f"exposure computed over residues {region_start}-{region_end} of the model "
            f"({len(subset)} of {len(residues)} modelled residues); the rest of the model is not part of the query"
        )
    return analysis


def analyse_exposure(
    residues: list[Residue],
    source: StructureSource,
    ph: float,
    sequence: str = "",
    point_count: int = DEFAULT_POINTS,
) -> ExposureAnalysis:
    if not residues:
        raise ValueError("analyse_exposure requires at least one residue")
    shrake_rupley(residues, point_count=point_count)
    charges = assign_charges(residues, ph)
    contact_residues = APOLAR
    contact_clusters = find_patches(
        residues,
        charges,
        threshold=BURIED_RELATIVE_ACCESSIBILITY,
        link_distance=CONTACT_LINK_DISTANCE_A,
        residue_filter=contact_residues,
    )
    patches = find_patches(
        residues, charges, threshold=BURIED_RELATIVE_ACCESSIBILITY, link_distance=PATCH_LINK_DISTANCE_A
    )
    analysis = ExposureAnalysis(
        source=source,
        residues=residues,
        charges=charges,
        patches=patches,
        contact_clusters=contact_clusters,
        total_asa=sum(residue.accessible_area for residue in residues),
        hydrophobic_asa=sum(
            residue.accessible_area for residue in residues if residue.one_letter in HYDROPHOBIC
        ),
        aromatic_asa=sum(
            residue.accessible_area for residue in residues if residue.one_letter in AROMATIC
        ),
        polar_asa=sum(residue.accessible_area for residue in residues if residue.one_letter in HBOND),
        charged_asa=sum(
            residue.accessible_area for residue in residues if residue.one_letter in (BASIC | ACIDIC)
        ),
        buried_hydrophobic_asa=sum(
            MAX_ASA.get(residue.one_letter, 200.0) - residue.accessible_area
            for residue in residues
            if residue.one_letter in HYDROPHOBIC
        ),
        net_charge=sum(charge.charge for charge in charges),
    )
    from .structio import max_dimension, radius_of_gyration

    analysis.radius_of_gyration = radius_of_gyration(residues)
    analysis.max_dimension = max_dimension(residues)
    modelled = "".join(residue.one_letter for residue in residues)
    if sequence:
        analysis.sequence_coverage = len(modelled) / len(sequence) if sequence else 0.0
        if abs(len(modelled) - len(sequence)) > 0 or modelled != sequence[: len(modelled)]:
            analysis.warnings.append(
                "modelled chain does not match the supplied sequence one-to-one; exposure is reported per modelled residue"
            )
    if source.kind == "predicted":
        analysis.warnings.append("exposure computed on a predicted model, not an experimental structure")
    return analysis


def patch_composition(analysis: ExposureAnalysis) -> dict[str, float]:
    """Aggregate exposed-residue composition.

    Fractions are exposed / reference for each residue class, which is the
    quantity that answers "how much of this protein's aromatic inventory could
    actually touch the plastic".
    """
    aromatic_reference = sum(
        MAX_ASA.get(residue.one_letter, 200.0) for residue in analysis.residues if residue.one_letter in AROMATIC
    )
    aromatic_exposed = sum(
        min(residue.accessible_area, MAX_ASA.get(residue.one_letter, 200.0))
        for residue in analysis.residues
        if residue.one_letter in AROMATIC
    )
    hydrophobic_reference = sum(
        MAX_ASA.get(residue.one_letter, 200.0) for residue in analysis.residues if residue.one_letter in HYDROPHOBIC
    )
    hydrophobic_exposed = sum(
        min(residue.accessible_area, MAX_ASA.get(residue.one_letter, 200.0))
        for residue in analysis.residues
        if residue.one_letter in HYDROPHOBIC
    )
    polar_reference = sum(
        MAX_ASA.get(residue.one_letter, 200.0) for residue in analysis.residues if residue.one_letter in HBOND
    )
    polar_exposed = sum(
        min(residue.accessible_area, MAX_ASA.get(residue.one_letter, 200.0))
        for residue in analysis.residues
        if residue.one_letter in HBOND
    )
    counts = Counter(residue.one_letter for residue in analysis.residues)
    exposed_counts = Counter(
        residue.one_letter
        for residue in analysis.residues
        if residue.relative_accessibility >= BURIED_RELATIVE_ACCESSIBILITY
    )
    return {
        "total_asa_a2": analysis.total_asa,
        "hydrophobic_exposed_fraction": safe_ratio(hydrophobic_exposed, hydrophobic_reference),
        "aromatic_exposed_fraction": safe_ratio(aromatic_exposed, aromatic_reference),
        "exposed_hydrophobic_area_a2": analysis.hydrophobic_asa,
        "exposed_aromatic_area_a2": analysis.aromatic_asa,
        "exposed_polar_area_a2": analysis.polar_asa,
        "polar_exposed_fraction_of_max": safe_ratio(polar_exposed, polar_reference),
        "aromatic_residue_exposure": safe_ratio(
            sum(exposed_counts[aa] for aa in AROMATIC), sum(counts[aa] for aa in AROMATIC)
        ),
        "hydrophobic_residue_exposure": safe_ratio(
            sum(exposed_counts[aa] for aa in HYDROPHOBIC), sum(counts[aa] for aa in HYDROPHOBIC)
        ),
        "aromatic_residues_total": float(sum(counts[aa] for aa in AROMATIC)),
        "aromatic_residues_exposed": float(sum(exposed_counts[aa] for aa in AROMATIC)),
        "hydrophobic_residues_total": float(sum(counts[aa] for aa in HYDROPHOBIC)),
        "hydrophobic_residues_exposed": float(sum(exposed_counts[aa] for aa in HYDROPHOBIC)),
        "hydrophobic_area_density": safe_ratio(
            analysis.hydrophobic_asa, analysis.total_asa
        ),
    }
