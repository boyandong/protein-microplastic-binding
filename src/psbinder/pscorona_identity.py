"""Stage 1's protein-group identity policy: one group, one sequence, or exclusion.

Why this module exists
----------------------
MaxQuant's unit of observation is the **protein group**, not a protein. A group is a set
of accessions that share enough peptides to be indistinguishable, and it is not guaranteed
to correspond to one sequence. The PS-corona workbook's ``T: Protein IDs`` column therefore
holds things like::

    P12763                                              one accession
    Q2UVX4;CON__sp|P12247|CO3_RABIT                     plus a contaminant
    Q3MHL4;A0A5G2Q7X1                                   two accessions, same protein, two species
    G3X7N4;A0A5G2R4C4                                   two accessions, same enzyme, two species

Treating the first accession as *the* protein is a convenience that the measurement does not
license. It silently discards the other accessions, and where those accessions belong to
different species it attributes a group-level measurement to one species. A model trained on
that label would be predicting a sequence that the experiment did not isolate.

The policy
----------
Stage 1's **primary** dataset contains only groups that resolve to a single sequence
identity. Everything else is excluded and reported with a reason. Nothing here looks at an
outcome: eligibility is decided from the accession list and the sequences alone, so the
exclusion cannot be tuned to a result.

Groups that are excluded are not lost. They are written out with their accessions, species
tags, resolution outcome and reason, so a later sensitivity analysis can pick them up
deliberately rather than by accident.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

#: UniProt's convention for a contaminant entry in a MaxQuant fasta: the accession is
#: prefixed ``CON__``. These are not proteins of the sample and never carry the label.
CONTAMINANT_PREFIX = "CON__"

SPECIES_TAGS = {"_BOVIN": "Bos taurus", "_PIG": "Sus scrofa", "_HUMAN": "Homo sapiens"}

#: Resolution outcomes, in the order they are tested.
INCLUDED = "included_single_sequence"
EXCLUDED_MULTI_ACCESSION = "excluded_multi_accession_distinct_sequences"
EXCLUDED_MULTI_ACCESSION_SAME_SEQUENCE = "excluded_multi_accession_identical_sequences"
EXCLUDED_NO_SEQUENCE = "excluded_no_resolvable_sequence"


@dataclass
class ProteinGroup:
    """One row's accession list and how it resolves to a sequence."""

    group_id: str
    accessions: list[str]
    contaminant_accessions: list[str]
    fasta_header: str
    sequence: str
    outcome: str
    reason: str
    n_distinct_sequences: int = 0
    species_from_header: list[str] = field(default_factory=list)
    accession_sequences: dict[str, str] = field(default_factory=dict)

    @property
    def included(self) -> bool:
        return self.outcome == INCLUDED

    def as_dict(self, include_sequences: bool = False) -> dict:
        payload = {
            "group_id": self.group_id,
            "accessions": self.accessions,
            "contaminant_accessions": self.contaminant_accessions,
            "outcome": self.outcome,
            "reason": self.reason,
            "n_distinct_sequences": self.n_distinct_sequences,
            "species_from_header": self.species_from_header,
            "sequence_length": len(self.sequence),
        }
        if include_sequences:
            payload["sequence"] = self.sequence
            payload["accession_sequences"] = self.accession_sequences
        return payload


@dataclass
class IdentityReport:
    """The whole resolution, with the rules and the counts that produced it."""

    groups: list[ProteinGroup] = field(default_factory=list)
    rules: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def included(self) -> list[ProteinGroup]:
        return [group for group in self.groups if group.included]

    def excluded(self) -> list[ProteinGroup]:
        return [group for group in self.groups if not group.included]

    def counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for group in self.groups:
            counts[group.outcome] = counts.get(group.outcome, 0) + 1
        return counts

    def as_dict(self, include_sequences: bool = False) -> dict:
        return {
            "n_groups": len(self.groups),
            "counts": self.counts(),
            "rules": self.rules,
            "notes": self.notes,
            "included": [g.as_dict(include_sequences) for g in self.included()],
            "excluded": [g.as_dict(include_sequences) for g in self.excluded()],
        }


def split_accessions(protein_ids: str) -> tuple[list[str], list[str]]:
    """Separate a group's accessions from its contaminant accessions.

    MaxQuant joins accessions with ``;``. A contaminant accession is prefixed ``CON__``
    and is not part of the sample, so it is removed from the candidate list and recorded
    separately: it must not be chosen as a representative, and it must not be counted as
    evidence that the group spans two proteins.
    """
    parts = [part.strip() for part in str(protein_ids or "").split(";") if part.strip()]
    sample = [part for part in parts if not part.startswith(CONTAMINANT_PREFIX)]
    contaminants = [part for part in parts if part.startswith(CONTAMINANT_PREFIX)]
    return sample, contaminants


def species_from_header(header: str) -> list[str]:
    """Species named anywhere in a fasta header, in order of appearance."""
    found = []
    for tag, name in SPECIES_TAGS.items():
        if tag in header and name not in found:
            found.append(name)
    return found


def resolve_group(
    group_id: str,
    protein_ids: str,
    fasta_header: str,
    sequences_by_accession: dict[str, str],
) -> ProteinGroup:
    """Decide whether one group maps to a single sequence identity.

    The rule, in order:

    1. strip contaminant accessions;
    2. if no accession survives, the group cannot be represented — exclude;
    3. look up every surviving accession's sequence;
    4. if any accession has no sequence, the identity is not established — exclude;
    5. if all sequences are identical, the group *is* one sequence — include, and this is
       the only case where several accessions still name one protein;
    6. otherwise the group spans distinct sequences — exclude.
    """
    sample, contaminants = split_accessions(protein_ids)
    header = str(fasta_header or "")
    species = species_from_header(header)

    if not sample:
        return ProteinGroup(
            group_id=group_id, accessions=[], contaminant_accessions=contaminants,
            fasta_header=header, sequence="", outcome=EXCLUDED_NO_SEQUENCE,
            reason="every accession in the group is a contaminant, so no sample protein "
                   "is identified",
            species_from_header=species,
        )

    lookup = {accession: sequences_by_accession.get(accession, "") for accession in sample}
    unresolved = [accession for accession, sequence in lookup.items() if not sequence]
    if unresolved:
        return ProteinGroup(
            group_id=group_id, accessions=sample, contaminant_accessions=contaminants,
            fasta_header=header, sequence="", outcome=EXCLUDED_NO_SEQUENCE,
            reason=f"{len(unresolved)} accession(s) could not be resolved to a sequence: "
                   f"{unresolved[:5]}",
            accession_sequences=lookup, species_from_header=species,
        )

    distinct = sorted(set(lookup.values()))
    if len(sample) == 1:
        return ProteinGroup(
            group_id=group_id, accessions=sample, contaminant_accessions=contaminants,
            fasta_header=header, sequence=distinct[0], outcome=INCLUDED,
            reason="a single accession resolving to a single sequence",
            n_distinct_sequences=1, accession_sequences=lookup, species_from_header=species,
        )
    if len(distinct) == 1:
        return ProteinGroup(
            group_id=group_id, accessions=sample, contaminant_accessions=contaminants,
            fasta_header=header, sequence=distinct[0],
            outcome=EXCLUDED_MULTI_ACCESSION_SAME_SEQUENCE,
            reason=f"{len(sample)} accessions that resolve to one identical sequence; the group "
                   "is unambiguous but is excluded from the primary set so that every included "
                   "group is a single accession",
            n_distinct_sequences=1, accession_sequences=lookup, species_from_header=species,
        )
    return ProteinGroup(
        group_id=group_id, accessions=sample, contaminant_accessions=contaminants,
        fasta_header=header, sequence="",
        outcome=EXCLUDED_MULTI_ACCESSION,
        reason=f"{len(sample)} accessions resolving to {len(distinct)} distinct sequences, so "
               "the group is not one protein sequence",
        n_distinct_sequences=len(distinct), accession_sequences=lookup,
        species_from_header=species,
    )


def build_identity_report(
    protein_ids: list[str],
    fasta_headers: list[str],
    sequences_by_accession: dict[str, str],
) -> IdentityReport:
    """Resolve every group in a dataset, in input order."""
    groups = [
        resolve_group(group_id, protein_ids=group_id, fasta_header=header,
                      sequences_by_accession=sequences_by_accession)
        for group_id, header in zip(protein_ids, fasta_headers, strict=False)
    ]
    return IdentityReport(
        groups=groups,
        rules=[
            "a group is a MaxQuant protein group, not a protein",
            "contaminant accessions (CON__ prefix) are removed before resolution",
            "only groups resolving to exactly one sequence identity enter Stage 1",
            "the representative accession is never chosen by position",
            "eligibility is decided from accession lists and sequences only, never from an outcome",
        ],
        notes=[
            "groups excluded here are recorded with their accessions and reasons so a later "
            "sensitivity analysis can include them deliberately",
            "multi-accession groups whose accessions share one identical sequence are excluded "
            "from the primary set even though they are unambiguous, so that every included group "
            "is a single accession and the rule stays checkable by inspection",
        ],
    )


def write_identity_report(path: Path, report: IdentityReport,
                          include_sequences: bool = False) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report.as_dict(include_sequences), indent=1, ensure_ascii=False),
                    encoding="utf-8")
    return path
