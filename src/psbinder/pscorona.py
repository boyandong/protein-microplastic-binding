"""PS corona as a surface-state *response* task, with its identifiability enforced.

Source: Brouwer et al. 2024, Part. Fibre Toxicol. 21:4, doi:10.1186/s12989-024-00563-z.
See data/raw/PROVENANCE_ps_corona_brouwer_2024.md for the retrieval record and the audit.

What this dataset can and cannot teach
--------------------------------------
It is **not** a generic corona training set, and it must not be used as one. The proteomics
design has four particle states crossed with two treatments:

    S = {100_N, 100_+, 100_-, 1000_N}      T = {serum, digested+serum}

so the identifiable effects are:

* ``charge response at 100 nm``            neutral -> positive, neutral -> negative
* ``size response for neutral PS``         100 -> 1000 nm

and the **size x charge interaction is not identifiable at all**, because ``1000_+`` and
``1000_-`` do not exist. That is a structural property of the experiment, not a data
shortage, and :func:`assert_identifiable` refuses to construct such a contrast rather than
letting a model extrapolate one from two marginal comparisons.

The endpoint is therefore a **response**, not an abundance:

    Delta_i = mean_r log2(LFQ)_i,condition_a - mean_r log2(LFQ)_i,condition_b

which is *protein-specific corona redistribution under a surface-state perturbation in a
fixed biofluid*. It is deliberately **not** named a charge effect: amine and carboxyl
modification changes surface chemistry as well as electrostatics, so attributing the whole
difference to charge would be an unsupported mechanism claim.

What this removes
-----------------
A protein's own bulk abundance, its species-domain baseline and the assay baseline are all
constant across the two conditions of a within-protein contrast, so they cancel to first
order. What survives is the surface response plus any domain-specific interaction. The
domain-specific part is real and is why this is an **auxiliary** task whose transfer must be
validated separately, not assumed.

Species
-------
The corona forms in fetal bovine serum plus porcine digestive fluid: 210 Bos taurus and 74
Sus scrofa proteins, **zero human**. Being non-human is not by itself disqualifying — a
within-protein contrast cancels the species baseline — but it means the residual
domain-specific interaction is not automatically transferable to human plasma.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import openpyxl

#: The four particle states that actually exist in the proteomics design.
PARTICLE_STATES: tuple[str, ...] = ("100_N", "100_+", "100_-", "1000_N")

#: The two treatments. Only ``serum`` is a valid training slice, because the imputation
#: share differs systematically between treatments (see the provenance record).
TREATMENTS: tuple[str, ...] = ("serum", "digested+serum")

#: Treatment -> column prefix in the source workbook.
TREATMENT_PREFIX = {"serum": "Ser_", "digested+serum": "DIG_SER_"}

#: Every LFQ column in the source workbook starts with this.
LFQ_PREFIX = "LFQ intensity "

#: Particle state -> column infix after the treatment prefix.
STATE_INFIX = {"100_N": "100", "100_+": "100_pos", "100_-": "100_neg", "1000_N": "1000"}

#: Column suffix -> particle state, per treatment, for parsing the source headers.
_INFIX_TO_STATE = {value: key for key, value in STATE_INFIX.items()}

#: The valley between the imputation mode and the abundance mode, from the pooled log2
#: histogram of all 6720 cells. Below ``VALLEY_LOW`` the density belongs to the
#: downshifted-normal imputation mode; above ``VALLEY_HIGH`` to the abundance mode; in
#: between the two are mixed and a cell cannot be assigned.
VALLEY_LOW = 21.0
VALLEY_HIGH = 23.25

#: Sources that make this dataset what it is.
SPECIES = ("Bos taurus", "Sus scrofa")
BIOFLUID = "fetal bovine serum, with porcine-origin digestive components"


def _imputation_probability(value: float) -> float:
    """Probability that one cell's value came from the imputation distribution.

    The source states that missing values were imputed from a normal distribution with a
    downshift of 3.0 after log2 transformation, and the pooled histogram shows the
    resulting low mode separated from the abundance mode by a valley. **That is evidence,
    not proof**: without the pre-imputation mask no cell can be shown to have been imputed.

    So this returns a degree of belief that is 1 below the valley, 0 above it, and linear
    in between. Callers must treat the result as ``suspected``, never as ``is_imputed``.
    """
    if value <= VALLEY_LOW:
        return 1.0
    if value >= VALLEY_HIGH:
        return 0.0
    return (VALLEY_HIGH - value) / (VALLEY_HIGH - VALLEY_LOW)


@dataclass
class CoronaContrast:
    """One protein's measured response to a surface-state change.

    ``reliability`` is the probability that both condition means rest on measured cells
    rather than on suspected imputed ones. It is not a quality score for the biology.
    """

    protein_id: str
    fasta_header: str
    state_a: str
    state_b: str
    treatment: str
    delta: float
    mean_a: float
    mean_b: float
    reliability: float
    variance_a: float
    variance_b: float
    n_measured_a: int
    n_measured_b: int
    species: str = ""

    @property
    def high_confidence(self) -> bool:
        """True only when every replicate on both sides is outside the valley."""
        return self.n_measured_a == 3 and self.n_measured_b == 3

    def as_dict(self) -> dict:
        return {
            "protein_id": self.protein_id,
            "species": self.species,
            "state_a": self.state_a,
            "state_b": self.state_b,
            "treatment": self.treatment,
            "delta_log2": round(self.delta, 4),
            "mean_a": round(self.mean_a, 3),
            "mean_b": round(self.mean_b, 3),
            "reliability": round(self.reliability, 3),
            "variance_a": round(self.variance_a, 4),
            "variance_b": round(self.variance_b, 4),
            "n_measured_a": self.n_measured_a,
            "n_measured_b": self.n_measured_b,
            "high_confidence": self.high_confidence,
        }


@dataclass
class CoronaDataset:
    """The contrast table, plus what produced it."""

    contrasts: list[CoronaContrast] = field(default_factory=list)
    treatment: str = "serum"
    n_proteins: int = 0
    source_file: str = ""
    notes: list[str] = field(default_factory=list)

    def by_task(self) -> dict[str, list[CoronaContrast]]:
        grouped: dict[str, list[CoronaContrast]] = {}
        for contrast in self.contrasts:
            grouped.setdefault(f"{contrast.state_a}->{contrast.state_b}", []).append(contrast)
        return grouped

    def as_dict(self) -> dict:
        return {
            "treatment": self.treatment,
            "n_proteins": self.n_proteins,
            "n_contrasts": len(self.contrasts),
            "source_file": self.source_file,
            "tasks": {key: len(value) for key, value in self.by_task().items()},
            "notes": self.notes,
        }


def parse_state(column_name: str, treatment: str) -> str | None:
    """Map an LFQ column name onto a particle state, or None if it is not one.

    Column names look like ``LFQ intensity Ser_100_1`` and
    ``LFQ intensity DIG_SER_100_neg_2``. The replicate suffix is always the final
    ``_<digit>``. Two earlier versions of this function were wrong in opposite directions:
    one tested for the replicate suffix and stripped it in the wrong order, so a state whose
    own name ends in a digit (``100``) was mistaken for a replicate marker; the next did not
    strip the ``LFQ intensity `` prefix at all, so nothing matched.
    """
    name = column_name
    if name.startswith(LFQ_PREFIX):
        name = name[len(LFQ_PREFIX):]
    prefix = TREATMENT_PREFIX[treatment]
    if not name.startswith(prefix):
        return None
    match = re.match(r"^(?P<state>.+)_(?P<replicate>\d+)$", name[len(prefix):])
    if not match:
        return None
    return _INFIX_TO_STATE.get(match.group("state"))


def _species_of(fasta_header: str) -> str:
    for tag, name in (("_BOVIN", "Bos taurus"), ("_PIG", "Sus scrofa"),
                      ("_HUMAN", "Homo sapiens")):
        if tag in fasta_header:
            return name
    return ""


def load_workbook_rows(path: Path):
    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    sheet = workbook["Raw data"]
    rows = sheet.iter_rows(values_only=True)
    header = list(next(rows))
    return workbook, header, rows


def build_contrasts(path: str | Path, treatment: str = "serum",
                    state_a: str = "100_N", state_b: str = "100_+"
                    ) -> CoronaDataset:
    """Build within-protein contrasts between two particle states.

    Refuses a pair the design cannot identify. See :func:`assert_identifiable`.
    """
    assert_identifiable(state_a, state_b)
    if treatment not in TREATMENTS:
        raise ValueError(f"unknown treatment '{treatment}'; expected one of {TREATMENTS}")
    if treatment != "serum":
        raise ValueError(
            "only the 'serum' treatment is a valid training slice. The imputation share is "
            "systematically higher in every digested condition (20.4-31.4%) than in every serum "
            "condition (15.7-18.2%), so a contrast involving digested samples is confounded with "
            "the imputation. See the provenance record."
        )

    source = Path(path)
    workbook, header, rows = load_workbook_rows(source)

    positions: dict[str, list[int]] = {state_a: [], state_b: []}
    for index, name in enumerate(header):
        if not isinstance(name, str):
            continue
        state = parse_state(name, treatment)
        if state in positions:
            positions[state].append(index)

    expected = 3
    for state, columns in positions.items():
        if len(columns) != expected:
            raise ValueError(
                f"expected {expected} replicate columns for state {state}, found {len(columns)}: "
                f"{[header[i] for i in columns]}"
            )

    index_protein = header.index("T: Protein IDs")
    index_fasta = header.index("T: Fasta headers")

    contrasts: list[CoronaContrast] = []
    for row in rows:
        protein_id = row[index_protein]
        if not protein_id:
            continue
        fasta = str(row[index_fasta] or "")
        values_a = [row[i] for i in positions[state_a]]
        values_b = [row[i] for i in positions[state_b]]
        if any(value is None for value in values_a + values_b):
            continue

        # Partial credit: a replicate below the valley is treated as suspected imputed, one
        # above as measured, and one inside the valley contributes a fractional weight.
        weights_a = [1.0 - _imputation_probability(float(value)) for value in values_a]
        weights_b = [1.0 - _imputation_probability(float(value)) for value in values_b]

        array_a = np.asarray(values_a, dtype=float)
        array_b = np.asarray(values_b, dtype=float)
        contrasts.append(CoronaContrast(
            protein_id=str(protein_id),
            fasta_header=fasta,
            state_a=state_a, state_b=state_b, treatment=treatment,
            delta=float(array_a.mean() - array_b.mean()),
            mean_a=float(array_a.mean()), mean_b=float(array_b.mean()),
            reliability=float(np.sqrt(np.mean(weights_a) * np.mean(weights_b))),
            variance_a=float(array_a.var(ddof=1)) if array_a.size > 1 else 0.0,
            variance_b=float(array_b.var(ddof=1)) if array_b.size > 1 else 0.0,
            n_measured_a=sum(1 for weight in weights_a if weight >= 1.0),
            n_measured_b=sum(1 for weight in weights_b if weight >= 1.0),
            species=_species_of(fasta),
        ))
    workbook.close()

    return CoronaDataset(
        contrasts=contrasts, treatment=treatment, n_proteins=len(contrasts),
        source_file=source.name,
        notes=[
            "delta is a within-protein contrast, so the protein's own abundance baseline, its "
            "species baseline and the assay baseline cancel to first order",
            "the endpoint is a surface-state RESPONSE, not a binding affinity and not an "
            "absolute corona abundance",
            "amine and carboxyl modification changes surface chemistry as well as electrostatics, "
            "so this must not be reported as a charge effect",
            f"reliability is derived from the log2 valley {VALLEY_LOW}-{VALLEY_HIGH}; cells below "
            "it are SUSPECTED imputed, which is evidence and not proof, because the source "
            "published no pre-imputation mask",
        ],
    )


def assert_identifiable(state_a: str, state_b: str) -> None:
    """Refuse contrasts the experimental design cannot identify.

    The size x charge interaction is the important refusal. With only ``1000_N`` measured at
    the larger size, there is no ``1000_+`` or ``1000_-``, so nothing in this experiment
    speaks to whether the charge effect differs by size. Comparing the two marginal effects
    and calling the difference an interaction would be manufacturing a result from an empty
    cell of the design.
    """
    for state in (state_a, state_b):
        if state not in PARTICLE_STATES:
            raise ValueError(
                f"unknown particle state '{state}'; the proteomics design has "
                f"{PARTICLE_STATES}. States such as '1000_+' and '1000_-' do not exist."
            )
    if state_a == state_b:
        raise ValueError("a contrast needs two different particle states")

    sizes = {state.split("_")[0] for state in (state_a, state_b)}
    charges = {state.split("_")[1] for state in (state_a, state_b)}
    if len(sizes) > 1 and len(charges) > 1:
        raise ValueError(
            f"the contrast {state_a} -> {state_b} changes size AND charge at once, so it "
            "confounds the two. The size x charge interaction is not identifiable in this "
            "dataset: 1000_+ and 1000_- were never measured, so there is no second size level "
            "for either charged state. Build the two marginal contrasts separately "
            "(100_N->100_+, 100_N->100_-, 100_N->1000_N) and report them as two independent "
            "one-axis effects."
        )


def dataset_card() -> dict:
    """The machine-readable positioning of this dataset. Not documentation — the schema."""
    return {
        "name": "ps_corona_brouwer_2024",
        "citation": "Brouwer H, Porbahaie M, Boeren S, Busch M, Bouwmeester H. "
                    "Part. Fibre Toxicol. 21:4 (2024)",
        "doi": "10.1186/s12989-024-00563-z",
        "dataset_doi": "10.6084/m9.figshare.c.7059092",
        "endpoint": "corona_surface_response",
        "supersedes_endpoint_label": "corona_enrichment",
        "endpoint_definition": (
            "within-protein change in log2 corona representation when the PS surface state is "
            "changed, holding the biofluid and the competing protein pool fixed"
        ),
        "not_an_endpoint_for": [
            "direct adsorption",
            "absolute binding affinity",
            "absolute corona abundance",
        ],
        "evidence_level": "EXPERIMENTAL_INDIRECT",
        "material": "polystyrene",
        "species": list(SPECIES),
        "biofluid": BIOFLUID,
        "particle_states": list(PARTICLE_STATES),
        "treatments": list(TREATMENTS),
        "valid_training_slice": "serum",
        "primary_task": "surface_state_response_at_100nm",
        "secondary_task": "neutral_size_response_100_to_1000nm",
        "identifiable": [
            "charge response at 100 nm (100_N -> 100_+, 100_N -> 100_-)",
            "size response for neutral PS (100_N -> 1000_N)",
        ],
        "not_identifiable": [
            "size x charge interaction (1000_+ and 1000_- were never measured)",
            "continuous size-response law (only two sizes, both neutral)",
            "serum vs digested quantitative effect (differential imputation)",
        ],
        "forbidden_uses": [
            "direct_adsorption calibration",
            "human corona calibration",
            "serum_vs_digested quantitative effect",
            "size_x_charge interaction",
            "continuous size-response law",
            "absolute binding affinity",
            "being pooled with human plasma corona data without an explicit domain term",
        ],
        "value_scale": "log2 LFQ intensity",
        "imputation": {
            "status": "suspected",
            "basis": "the source states missing values were imputed from a normal distribution "
                     "with downshift 3.0; the pooled histogram shows a separate low mode",
            "not_proven_because": "no pre-imputation mask was published",
            "valley_log2": [VALLEY_LOW, VALLEY_HIGH],
            "reported_as": "reliability in [0,1] per contrast, never as is_imputed",
        },
        "replicates": 3,
        "n_proteins": 280,
        "provenance_record": "data/raw/PROVENANCE_ps_corona_brouwer_2024.md",
    }


def validate_card(card: dict) -> list[str]:
    """Check the card against the design it claims to describe."""
    problems: list[str] = []
    states = set(card["particle_states"])

    # Every charge level at the large size would be needed for the interaction.
    for charge in ("+", "-"):
        if f"1000_{charge}" in states:
            problems.append(f"1000_{charge} is listed as measured but the source has no such column")
    if card["valid_training_slice"] != "serum":
        problems.append("only the serum slice is valid; the digested slice is differentially imputed")

    # The card must forbid exactly the interactions that are structurally absent.
    for required in ("size_x_charge interaction", "human corona calibration"):
        if required not in card["forbidden_uses"]:
            problems.append(f"forbidden_uses must include '{required}'")
    if "size x charge interaction (1000_+ and 1000_- were never measured)" not in card["not_identifiable"]:
        problems.append("not_identifiable must state why the interaction is absent")

    if card["imputation"]["status"] != "suspected":
        problems.append("imputation status must be 'suspected', not a definite flag")
    if card["endpoint"] != "corona_surface_response":
        problems.append("endpoint must be corona_surface_response, not an abundance endpoint")
    return problems
