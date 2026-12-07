"""Peptix backend package for multi-direction peptide Excel scoring and ranking."""

import hashlib
import os
from pathlib import Path

# Polyfill hashlib.file_digest for Python 3.10 runtimes (e.g. cloud containers).
if not hasattr(hashlib, "file_digest"):
    def _file_digest(fileobj, digest, /):
        hasher = hashlib.new(digest) if isinstance(digest, str) else digest()
        while chunk := fileobj.read(262144):
            hasher.update(chunk)
        return hasher

    hashlib.file_digest = _file_digest  # type: ignore[attr-defined]

PEPTIX_ROOT = Path(__file__).resolve().parents[1]
AI_MOLINGA_ROOT = PEPTIX_ROOT.parent
PLATFORM_ROOT = Path(os.environ.get("PEPTIX_PLATFORM_ROOT", str(AI_MOLINGA_ROOT / "deliverables" / "peptide-platform-phase1")))
PSBINDER_SRC = AI_MOLINGA_ROOT / "deliverables" / "Moringa-PepBD-20261126" / "src"
AI_MORINGA_ROOT = AI_MOLINGA_ROOT
DEFAULT_ENCODER_DIR = (
    AI_MORINGA_ROOT
    / "cache"
    / "huggingface"
    / "hub"
    / "models--facebook--esm2_t12_35M_UR50D"
    / "snapshots"
    / "6fbf070e65b0b7291e7bbcd451118c216cff79d8"
)
if "PEPTIX_ENCODER_DIR" in os.environ:
    DEFAULT_ENCODER_DIR = Path(os.environ["PEPTIX_ENCODER_DIR"])
