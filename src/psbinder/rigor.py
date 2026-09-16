"""Provenance for every number the system uses, and for what it can actually do.

Two ideas are enforced here.

**Value provenance.** A constant must declare where it came from. ``fitted``
means it was calibrated against data and names that data; ``literature`` means
it is read off a published relation; ``assumed`` means a human chose it; and
``unknown`` means we do not have it. A run reports the worst provenance that
materially influences its answer, so an assumed constant can never silently
decide the result.

**Capability.** A branch must declare whether it ran, was skipped, or is not
implemented at all. That is what stops an unimplemented learned model from being
reported as if it had contributed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# Ordered worst-first for reporting the weakest link in a chain of reasoning.
# "definition" sits at the strong end because a relation fixed by physics or by a
# standard convention cannot be wrong in the way a fitted or assumed number can.
PROVENANCE_ORDER = ["unknown", "assumed", "literature", "fitted", "definition", "measured"]

PROVENANCE_SYMBOL = {
    "measured": "measured",
    "definition": "definition",
    "fitted": "fitted",
    "literature": "literature",
    "assumed": "assumed",
    "unknown": "unknown",
}

CAPABILITY_STATES = ("available", "skipped", "not_implemented", "unavailable")


@dataclass
class Value:
    """One number, with everything needed to judge how much to trust it."""

    name: str
    value: float | None
    unit: str = ""
    provenance: str = "assumed"
    source: str = ""
    uncertainty: float | None = None
    notes: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.provenance not in PROVENANCE_ORDER:
            raise ValueError(
                f"{self.name}: provenance must be one of {PROVENANCE_ORDER}, got '{self.provenance}'"
            )

    @property
    def known(self) -> bool:
        return self.value is not None

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "value": self.value,
            "unit": self.unit,
            "provenance": self.provenance,
            "source": self.source,
            "uncertainty": self.uncertainty,
            "notes": self.notes,
        }


@dataclass
class Capability:
    """Whether one branch of the system actually contributed."""

    name: str
    state: str = "not_implemented"
    reason: str = ""
    detail: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.state not in CAPABILITY_STATES:
            raise ValueError(f"{self.name}: state must be one of {CAPABILITY_STATES}, got '{self.state}'")

    @property
    def contributed(self) -> bool:
        return self.state == "available"

    def as_dict(self) -> dict[str, Any]:
        return {"name": self.name, "state": self.state, "reason": self.reason, "detail": self.detail}


def weakest_provenance(values: list[Value], min_abs_value: float = 0.0,
                       max_abs_value: float | None = None) -> str:
    """Weakest provenance among values that actually matter.

    ``min_abs_value`` lets a caller ignore quantities that are present but too
    small to change an answer, so a negligible term does not drag the reported
    provenance down to ``assumed``. ``max_abs_value`` does the opposite: a
    dimensionless bookkeeping constant such as a screening ratio is not an energy
    and must not be judged as if it were one.
    """
    material = [
        item for item in values
        if item.known
        and abs(float(item.value)) > min_abs_value
        and (max_abs_value is None or abs(float(item.value)) <= max_abs_value)
    ]
    if not material:
        return "unknown"
    # "measured" is the best possible provenance and never degrades the result,
    # so it is excluded from the weakest-link search.
    degradable = [item for item in material if item.provenance != "measured"]
    if not degradable:
        return "measured"
    return min(degradable, key=lambda item: PROVENANCE_ORDER.index(item.provenance)).provenance


def summarise_provenance(values: list[Value]) -> dict[str, list[str]]:
    summary: dict[str, list[str]] = {key: [] for key in PROVENANCE_ORDER}
    for item in values:
        summary[item.provenance].append(item.name)
    return {key: sorted(names) for key, names in summary.items() if names}


# --------------------------------------------------------------------------
# Capability probing
# --------------------------------------------------------------------------

EMBEDDING_BACKENDS: dict[str, dict[str, Any]] = {
    "esm": {
        "module": "torch",
        "package": "torch + transformers + a downloadable ESM checkpoint",
        "description": "ESM-2 protein language model embeddings (frozen backbone)",
    },
    "prott5": {
        "module": "torch",
        "package": "torch + transformers + a downloadable ProtT5 checkpoint",
        "description": "ProtT5 protein language model embeddings (frozen backbone)",
    },
    "structural": {
        "module": "numpy",
        "package": "numpy",
        "description": "structure/sequence composition encoder built from coordinates and residue scales",
    },
}


def probe_embedding_backends() -> dict[str, Capability]:
    """Report which representation backends can run in this environment.

    Never raises: a missing dependency becomes a declared capability gap rather
    than a silent fallback to zeros.
    """
    import importlib.util

    capabilities: dict[str, Capability] = {}
    for name, spec in EMBEDDING_BACKENDS.items():
        try:
            found = importlib.util.find_spec(spec["module"]) is not None
        except (ImportError, ValueError):
            found = False
        if found:
            capabilities[name] = Capability(
                name=f"embedding:{name}",
                state="available",
                reason="",
                detail={"description": spec["description"]},
            )
        else:
            capabilities[name] = Capability(
                name=f"embedding:{name}",
                state="unavailable",
                reason=f"python module '{spec['module']}' is not installed ({spec['package']})",
                detail={"description": spec["description"]},
            )
    return capabilities


def missing_packages_for(backend: str) -> str:
    spec = EMBEDDING_BACKENDS.get(backend)
    return spec["package"] if spec else "unknown backend"
