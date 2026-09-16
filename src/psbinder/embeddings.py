"""The deep branch's representation layer.

What this branch is for
-----------------------
The prior branch encodes mechanisms we already understand. It cannot represent a
regularity nobody has written down yet. This branch exists to learn those, from
protein representations, plastic descriptors and experimental context, with the
prior kept outside it so that "known" and "unknown" stay separable.

Backends
--------
``esm``        ESM-2 embeddings through a frozen pretrained checkpoint.
               **Not runnable in this environment**: PyTorch is not installed.
``prott5``     ProtT5 embeddings, same dependency situation.
``structural`` a composition/exposure encoder computed from residue scales and
               SASA with a fixed random projection. Deterministic, dependency-free,
               and *not pretrained* - it is a diagnostic stand-in that keeps the
               interface exercised until a language-model backend is available.

A backend that cannot run reports ``unavailable`` and the caller must not pretend
otherwise. See :func:`psbinder.rigor.probe_embedding_backends`.

Embeddings are cached on disk keyed by the sequence, the backend, the backend
configuration and an encoder version, so an expensive backbone is never run twice
for the same input.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .geometry import AROMATIC, HBOND, KYTE_DOOLITTLE, MAX_ASA, residue_charge
from .models import Environment, ExposureAnalysis, PlasticSurface
from .plastic import resolve_surface_charge
from .rigor import Capability, probe_embedding_backends

ENCODER_VERSION = "2"
DEFAULT_EMBEDDING_DIM = 256
RANDOM_PROJECTION_SEED = 20240917
SEQUENCE_WINDOW = 8          # residues either side, for the local composition term

# Per-residue scales used by the structural encoder. These are raw
# physicochemical quantities, deliberately *not* the mechanism branch's energetic
# concepts: the learned branch must be able to represent something the prior
# branch does not.
RESIDUE_VOLUME = {
    "A": 88.6, "R": 173.4, "N": 114.1, "D": 111.1, "C": 108.5, "E": 138.4,
    "Q": 143.8, "G": 60.1, "H": 153.2, "I": 166.7, "L": 166.7, "K": 168.6,
    "M": 162.9, "F": 189.9, "P": 112.7, "S": 89.0, "T": 116.1, "W": 227.8,
    "Y": 193.6, "V": 140.0,
}
RESIDUE_POLARITY = {
    "A": 0.0, "R": 0.9, "N": 0.8, "D": 1.0, "C": 0.2, "E": 1.0, "Q": 0.8,
    "G": 0.0, "H": 0.7, "I": 0.0, "L": 0.0, "K": 0.9, "M": 0.1, "F": 0.0,
    "P": 0.1, "S": 0.5, "T": 0.5, "W": 0.1, "Y": 0.4, "V": 0.0,
}
RESIDUE_FLEXIBILITY = {
    "A": 0.36, "R": 0.53, "N": 0.46, "D": 0.51, "C": 0.35, "E": 0.50,
    "Q": 0.49, "G": 0.54, "H": 0.32, "I": 0.46, "L": 0.37, "K": 0.47,
    "M": 0.30, "F": 0.31, "P": 0.51, "S": 0.51, "T": 0.44, "W": 0.31,
    "Y": 0.42, "V": 0.39,
}
AMINO_ACIDS = sorted(MAX_ASA)

PER_RESIDUE_CHANNELS = 10  # one-hot(20 pooled) + 6 scales + 3 exposure + charge


def _sequence_of(analysis: ExposureAnalysis | None, fallback: str) -> str:
    if analysis is not None and analysis.residues:
        return "".join(residue.one_letter for residue in analysis.residues)
    return fallback


def _pooled_composition(sequence: str) -> np.ndarray:
    """One 20-vector of amino-acid composition, used as the pooled identity part."""
    vector = np.zeros(20, dtype=np.float64)
    if not sequence:
        return vector
    for index, residue in enumerate(AMINO_ACIDS):
        vector[index] = sequence.count(residue) / len(sequence)
    return vector


def per_residue_matrix(sequence: str, analysis: ExposureAnalysis | None) -> np.ndarray:
    """Per-residue feature matrix, shape (length, PER_RESIDUE_CHANNELS).

    Channels: 20 composition indicators are *not* per residue; instead each row
    carries the six continuous scales, three exposure/neighbourhood terms and the
    fractional charge, while the pooled 20-vector is appended after pooling. This
    keeps the matrix narrow and interpretable.
    """
    length = max(1, len(sequence))
    matrix = np.zeros((length, PER_RESIDUE_CHANNELS), dtype=np.float64)
    exposure = {residue.index: residue for residue in analysis.residues} if analysis else {}
    accessibility = np.zeros(length, dtype=np.float64)
    for position, residue in enumerate(sequence):
        row = matrix[position]
        row[0] = KYTE_DOOLITTLE.get(residue, 0.0) / 4.5
        row[1] = RESIDUE_VOLUME.get(residue, 120.0) / 230.0
        row[2] = RESIDUE_POLARITY.get(residue, 0.0)
        row[3] = RESIDUE_FLEXIBILITY.get(residue, 0.4)
        row[4] = 1.0 if residue in AROMATIC else 0.0
        row[5] = 1.0 if residue in HBOND else 0.0
        row[6] = residue_charge(residue, 7.0)     # pH-independent proxy channel
        modelled = exposure.get(position + 1)
        if modelled is not None:
            row[7] = min(1.5, modelled.relative_accessibility)
            row[8] = 1.0 if modelled.relative_accessibility >= 0.25 else 0.0
            accessibility[position] = row[7]
        row[9] = 0.0
    # local accessibility density: how buried the neighbourhood is
    if length:
        window = max(1, SEQUENCE_WINDOW)
        kernel = np.ones(2 * window + 1) / (2 * window + 1)
        padded = np.pad(accessibility, window, mode="edge")
        density = np.convolve(padded, kernel, mode="valid")
        matrix[:, 9] = density[:length]
    return matrix


def _random_projection(input_dim: int, output_dim: int) -> np.ndarray:
    rng = np.random.default_rng(RANDOM_PROJECTION_SEED)
    scale = 1.0 / math.sqrt(max(1, input_dim))
    return rng.normal(0.0, scale, size=(input_dim, output_dim))


class Embedder:
    """Base class. Subclasses must set ``name`` and implement ``encode``."""

    name = "base"
    pretrained = False
    trainable_backbone = False

    def encode(self, sequence: str, analysis: ExposureAnalysis | None) -> np.ndarray:
        raise NotImplementedError

    def describe(self) -> dict:
        return {
            "backend": self.name,
            "pretrained": self.pretrained,
            "trainable_backbone": self.trainable_backbone,
            "encoder_version": ENCODER_VERSION,
        }


class StructuralEmbedder(Embedder):
    """Deterministic composition/exposure encoder: no pretrained weights.

    This is a stand-in, and it is labelled as one everywhere it surfaces. It gives
    the learned head a real, non-degenerate input so the pipeline, caching and
    fusion can be built and tested, but it is **not** a protein language model and
    its features are not independent of the mechanism branch's inputs.
    """

    name = "structural"
    pretrained = False

    def __init__(self, dimension: int = DEFAULT_EMBEDDING_DIM) -> None:
        self.dimension = dimension
        self._projection: np.ndarray | None = None
        self._projection_dim: int | None = None

    def _ensure_projection(self, input_dim: int) -> np.ndarray:
        if self._projection is None or self._projection_dim != input_dim:
            self._projection = _random_projection(input_dim, self.dimension)
            self._projection_dim = input_dim
        return self._projection

    def encode(self, sequence: str, analysis: ExposureAnalysis | None) -> np.ndarray:
        residues = _sequence_of(analysis, sequence)
        matrix = per_residue_matrix(residues, analysis)
        pooled = np.concatenate([
            matrix.mean(axis=0) if matrix.size else np.zeros(PER_RESIDUE_CHANNELS),
            matrix.max(axis=0) if matrix.size else np.zeros(PER_RESIDUE_CHANNELS),
            _pooled_composition(residues),
        ])
        projection = self._ensure_projection(pooled.shape[0])
        embedding = np.tanh(pooled @ projection)
        norm = float(np.linalg.norm(embedding))
        if norm > 0:
            embedding = embedding / norm * math.sqrt(self.dimension)
        return embedding.astype(np.float64)


class TorchProteinEmbedder(Embedder):
    """ESM-2 / ProtT5 embeddings through a frozen pretrained checkpoint.

    The model runs in an isolated interpreter (see :mod:`psbinder.esm_worker`)
    because the repository's own environment intentionally has no deep-learning
    stack. If that environment or the checkpoint is unavailable, this raises and
    the caller reports the branch as unavailable; it never returns a fake vector.
    """

    pretrained = True

    def __init__(self, model_name: str, backend: str, worker_config=None) -> None:
        self.model_name = model_name
        self.name = backend
        self.worker_config = worker_config

    @property
    def dimension(self) -> int:
        """Embedding width for the configured model."""
        return {"esm": 480, "esm650m": 1280, "prott5": 1024}.get(self.name, 480)

    def encode(self, sequence: str, analysis: ExposureAnalysis | None) -> np.ndarray:
        from .esm_worker import WorkerConfig, run_worker

        residues = _sequence_of(analysis, sequence)
        config = self.worker_config or WorkerConfig()
        result = run_worker([residues], self.name, config)
        if not result.ok:
            raise RuntimeError(result.error)
        if not result.embeddings or not result.embeddings[0].get("ok"):
            error = (result.embeddings[0].get("error") if result.embeddings else "no embedding returned")
            raise RuntimeError(f"worker returned no embedding: {error}")
        return np.asarray(result.embeddings[0]["embedding"], dtype=np.float64)

    def describe(self) -> dict:
        from .esm_worker import WorkerConfig

        config = self.worker_config or WorkerConfig()
        return {
            **super().describe(),
            "model_name": self.model_name,
            "pretrained": True,
            "pooling": config.pooling,
            "isolated_python": str(config.python),
        }


def build_embedder(backend: str, dimension: int = DEFAULT_EMBEDDING_DIM,
                   worker_config=None) -> tuple[Embedder | None, Capability]:
    """Return an embedder and an honest capability record."""
    if backend == "structural":
        capability = Capability(
            name="embedding:structural",
            state="available",
            reason="",
            detail={"description": "composition/exposure encoder, NOT pretrained; a test stand-in"},
        )
        return StructuralEmbedder(dimension=dimension), capability

    if backend not in ("esm", "esm650m", "prott5"):
        return None, Capability(
            name=f"embedding:{backend}",
            state="not_implemented",
            reason=f"unknown embedding backend '{backend}'",
        )

    from .esm_worker import BACKEND_MODELS, WorkerConfig, environment_report

    config = worker_config or WorkerConfig()
    report = environment_report(config)
    model_name = BACKEND_MODELS[backend]
    if report.get("error"):
        return None, Capability(
            name=f"embedding:{backend}",
            state="unavailable",
            reason=report["error"],
            detail={"model_name": model_name, "environment": report},
        )
    if not str(report.get("torch", "")).startswith(("1.", "2.", "3.")):
        return None, Capability(
            name=f"embedding:{backend}",
            state="unavailable",
            reason=f"torch is not importable in the isolated environment: {report.get('torch')}",
            detail={"model_name": model_name, "environment": report},
        )

    # "torch is installed" is not the same as "this model has been run here". A
    # checkpoint that has never been downloaded is reported as untested rather
    # than available, so a capability claim always corresponds to something that
    # actually happened.
    from .esm_worker import model_is_cached

    if not model_is_cached(model_name, config):
        return None, Capability(
            name=f"embedding:{backend}",
            state="unavailable",
            reason=(
                f"the checkpoint for {model_name} is not present in the local cache, so this backend has "
                "never been run here; use it once with network access to download it"
            ),
            detail={"model_name": model_name, "torch": report.get("torch"),
                    "transformers": report.get("transformers")},
        )

    return TorchProteinEmbedder(model_name, backend, worker_config=config), Capability(
        name=f"embedding:{backend}",
        state="available",
        reason="",
        detail={
            "model_name": model_name,
            "torch": report.get("torch"),
            "transformers": report.get("transformers"),
            "pooling": config.pooling,
            "checkpoint_cached": True,
        },
    )


# --------------------------------------------------------------------------
# Context vector
# --------------------------------------------------------------------------


def context_vector(
    surface: PlasticSurface,
    environment: Environment,
    constants: dict[str, float],
) -> tuple[np.ndarray, list[str], list[str]]:
    """Plastic + environment context. Returns (vector, names, missing field names)."""
    from .environment import debye_length_nm, ionic_strength_from_composition

    charge = resolve_surface_charge(surface, environment)
    ionic = ionic_strength_from_composition(environment)
    debye = debye_length_nm(ionic["value"], environment.temperature_c or 25.0)

    values: list[float] = []
    names: list[str] = []
    missing: list[str] = []

    def add(name: str, value: float | None, default: float = 0.0) -> None:
        names.append(name)
        if value is None:
            missing.append(name)
            values.append(default)
        else:
            values.append(float(value))

    # Missing entries get an explicit "is it missing" companion channel so the
    # learned head can distinguish 0 from unknown.
    polymer_flags = {
        "is_PS": 1.0 if surface.polymer.upper() == "PS" else 0.0,
        "is_PE": 1.0 if surface.polymer.upper() == "PE" else 0.0,
        "is_PET": 1.0 if surface.polymer.upper() == "PET" else 0.0,
        "is_PMMA": 1.0 if surface.polymer.upper() == "PMMA" else 0.0,
        "is_PVC": 1.0 if surface.polymer.upper() == "PVC" else 0.0,
        "is_PP": 1.0 if surface.polymer.upper() == "PP" else 0.0,
    }
    for key, value in polymer_flags.items():
        names.append(key)
        values.append(value)

    group_flags = {
        "group_none": 1.0 if surface.functional_group.lower() == "none" else 0.0,
        "group_sulfate": 1.0 if surface.functional_group.lower() == "sulfate" else 0.0,
        "group_carboxyl": 1.0 if surface.functional_group.lower() == "carboxyl" else 0.0,
        "group_amine": 1.0 if surface.functional_group.lower() in ("amine", "amino") else 0.0,
        "group_hydroxyl": 1.0 if surface.functional_group.lower() in ("hydroxyl", "oxidized", "oxidised") else 0.0,
        "group_unknown": 1.0 if surface.functional_group.lower() in ("", "unknown") else 0.0,
    }
    for key, value in group_flags.items():
        names.append(key)
        values.append(value)

    form_flags = {
        "form_film": 1.0 if (surface.form or "").lower() == "film" else 0.0,
        "form_particle": 1.0 if (surface.form or "").lower() == "particle" else 0.0,
        "form_unknown": 1.0 if (surface.form or "").lower() not in ("film", "particle") else 0.0,
    }
    for key, value in form_flags.items():
        names.append(key)
        values.append(value)

    def add_scaled(name: str, value: float | None, scale: float, default: float = 0.0) -> None:
        names.append(name)
        if value is None:
            missing.append(name)
            values.append(default)
        else:
            values.append(float(value) / scale)
        names.append(f"{name}__missing")
        values.append(1.0 if value is None else 0.0)

    add_scaled("ph", environment.ph, 7.0)
    add_scaled("ionic_strength_m", ionic["value"], 0.1)
    add_scaled("debye_length_nm", None if ionic["value"] is None else debye, 10.0)
    add_scaled("temperature_c", environment.temperature_c, 25.0)
    add_scaled("protein_concentration_mg_ml", environment.protein_concentration_mg_ml, 1.0)
    add_scaled("plastic_concentration_mg_ml", environment.plastic_concentration_mg_ml, 1.0)
    add_scaled("incubation_time_h", environment.incubation_time_h, 24.0)
    add_scaled("log10_ionic_strength", None if ionic["value"] in (None, 0) else math.log10(ionic["value"]), 1.0)
    add_scaled("contact_angle_deg", surface.water_contact_angle_deg, 90.0)
    add_scaled("particle_diameter_nm", surface.particle_diameter_nm, 100.0)
    add_scaled("surface_charge_density_c_m2", charge["value"], 0.01)
    add_scaled("aged", None if surface.aged is None else float(surface.aged), 1.0)

    # The physically meaningful ratio: protein mass offered per unit plastic area.
    if (
        environment.protein_concentration_mg_ml is not None
        and environment.plastic_concentration_mg_ml not in (None, 0)
    ):
        ratio = environment.protein_concentration_mg_ml / environment.plastic_concentration_mg_ml
        names.append("protein_to_plastic_mass_ratio__log10")
        values.append(math.log10(max(ratio, 1e-9)))
    else:
        names.append("protein_to_plastic_mass_ratio__log10")
        values.append(0.0)
        missing.append("protein_to_plastic_mass_ratio")
        names.append("protein_to_plastic_mass_ratio__missing")
        values.append(1.0)

    return np.asarray(values, dtype=np.float64), names, missing


# --------------------------------------------------------------------------
# Cache
# --------------------------------------------------------------------------


@dataclass
class EmbeddingCache:
    directory: Path
    enabled: bool = True
    hits: int = 0
    misses: int = 0
    written: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.directory = Path(self.directory)

    @staticmethod
    def key(sequence: str, backend: str, dimension: int, extra: str = "") -> str:
        digest = hashlib.sha256()
        digest.update(sequence.encode("utf-8"))
        digest.update(b"|")
        digest.update(backend.encode("utf-8"))
        digest.update(b"|")
        digest.update(str(dimension).encode("utf-8"))
        digest.update(b"|")
        digest.update(ENCODER_VERSION.encode("utf-8"))
        digest.update(b"|")
        digest.update(extra.encode("utf-8"))
        return digest.hexdigest()[:32]

    def get(self, key: str) -> np.ndarray | None:
        if not self.enabled:
            return None
        path = self.directory / f"{key}.json"
        if not path.is_file():
            self.misses += 1
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            self.misses += 1
            return None
        self.hits += 1
        return np.asarray(payload["embedding"], dtype=np.float64)

    def put(self, key: str, embedding: np.ndarray, meta: dict) -> None:
        if not self.enabled:
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / f"{key}.json"
        path.write_text(
            json.dumps({"meta": meta, "embedding": embedding.tolist()}, ensure_ascii=False),
            encoding="utf-8",
        )
        self.written.append(str(path))

    def describe(self) -> dict:
        return {
            "directory": str(self.directory),
            "enabled": self.enabled,
            "hits": self.hits,
            "misses": self.misses,
            "files_written": len(self.written),
        }

    # -- sequence keyed helpers, used by the batch embedding path -------------

    def _sequence_path(self, sequence: str, backend: str) -> Path:
        digest = hashlib.sha256()
        digest.update(b"seq|")
        digest.update(backend.encode("utf-8"))
        digest.update(b"|")
        digest.update(sequence.upper().encode("utf-8"))
        return self.directory / f"{digest.hexdigest()[:32]}.json"

    def get_sequence(self, sequence: str, backend: str) -> list[float] | None:
        if not self.enabled:
            return None
        path = self._sequence_path(sequence, backend)
        if not path.is_file():
            self.misses += 1
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            self.misses += 1
            return None
        self.hits += 1
        return list(payload["embedding"])

    def put_sequence(self, sequence: str, backend: str, vector: list[float]) -> None:
        if not self.enabled:
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self._sequence_path(sequence, backend)
        path.write_text(
            json.dumps(
                {"meta": {"backend": backend, "encoder_version": ENCODER_VERSION,
                          "sequence_length": len(sequence)},
                 "embedding": vector},
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        self.written.append(str(path))


def compute_embedding(
    sequence: str,
    analysis: ExposureAnalysis | None,
    backend: str,
    cache: EmbeddingCache,
    dimension: int = DEFAULT_EMBEDDING_DIM,
) -> tuple[np.ndarray | None, Capability, dict]:
    """Return (embedding, capability, info). Never fabricates an embedding."""
    embedder, capability = build_embedder(backend, dimension=dimension)
    if embedder is None:
        return None, capability, {"cache": cache.describe()}
    residues = _sequence_of(analysis, sequence)
    key = EmbeddingCache.key(residues, embedder.name, dimension)
    cached = cache.get(key)
    if cached is not None:
        return cached, capability, {"cache": cache.describe(), "from_cache": True, "key": key}
    try:
        embedding = embedder.encode(sequence, analysis)
    except Exception as exc:  # noqa: BLE001 - becomes a declared capability gap
        capability = Capability(
            name=f"embedding:{backend}",
            state="unavailable",
            reason=f"encoding failed: {type(exc).__name__}: {exc}",
        )
        return None, capability, {"cache": cache.describe(), "key": key}
    cache.put(key, embedding, {"backend": embedder.name, "dimension": dimension,
                               "encoder_version": ENCODER_VERSION,
                               "describe": embedder.describe()})
    return embedding, capability, {"cache": cache.describe(), "from_cache": False, "key": key}
