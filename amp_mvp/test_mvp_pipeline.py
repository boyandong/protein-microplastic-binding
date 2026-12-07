"""Unit tests for biophysical calculations, anti-leakage scaling, and Pareto front logic."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

MVP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(MVP_DIR))

from evaluate_mvp import evaluate_modification_pairs, pareto_layers  # noqa: E402
from features import extract_sequence_physics  # noqa: E402
from models import impute_and_scale  # noqa: E402


def test_modification_pairs_tie_guard() -> None:
    samples = {
        1: SimpleNamespace(sequence="KLR"),
        2: SimpleNamespace(sequence="klR"),
    }
    ids_te = np.array([1, 2])
    y_te = np.array([[0.5, np.nan, np.nan, 1.0], [1.2, np.nan, np.nan, 2.0]], dtype=np.float32)
    # Tiny FP32 jitter (1e-7) must count strictly as a tie, not both tie and correct
    arms = {"fp32_tie": (np.array([[1.0, 0, 0, 1.0], [1.0 + 1e-7, 0, 0, 1.0]], dtype=np.float32), np.zeros((2, 4)))}
    res = evaluate_modification_pairs(samples, ids_te, y_te, arms)
    ec = res["Escherichia coli"]["arms"]["fp32_tie"]
    assert ec["ties"] == 1 and ec["correct"] == 0 and ec["wrong"] == 0


def _make_sample(seq: str, nterm=None, cterm=None, bonds=None):
    return SimpleNamespace(sequence=seq, nterminal=nterm, cterminal=cterm, bonds=bonds or [])


def test_charge_responds_to_terminal_caps() -> None:
    s_free = _make_sample("KLAKLAKKLAKLAK")
    s_amd = _make_sample("KLAKLAKKLAKLAK", cterm="AMD")
    s_act = _make_sample("KLAKLAKKLAKLAK", nterm="ACT")
    f_free, names = extract_sequence_physics(s_free)
    f_amd, _ = extract_sequence_physics(s_amd)
    f_act, _ = extract_sequence_physics(s_act)
    idx_q74 = names.index("net_q_pH74")
    # C-term amidation removes negative carboxylate (~ +1 charge at pH 7.4)
    assert f_amd[idx_q74] - f_free[idx_q74] > 0.95
    # N-term acetylation removes positive N-terminus (~ -0.8 charge at pH 7.4 since N-term pKa ~8.0)
    assert f_free[idx_q74] - f_act[idx_q74] > 0.70


def test_impute_and_scale_no_eval_leakage() -> None:
    X_tr = np.array([[1.0, np.nan], [3.0, 10.0], [5.0, 20.0]], dtype=np.float32)
    X_ev = np.array([[1000.0, np.nan], [2.0, 30.0]], dtype=np.float32)
    X_tr_n, X_ev_n, mean, std = impute_and_scale(X_tr, X_ev)
    # Train median for col 1 is 15.0 -> train mean col 1 is (15+10+20)/3 = 15.0 -> eval NaN maps to 0.0 standardized
    assert abs(float(mean[0]) - 3.0) < 1e-5
    assert abs(float(mean[1]) - 15.0) < 1e-5
    assert abs(float(X_ev_n[0, 1])) < 1e-5


def test_pareto_layers() -> None:
    # Minimize x (MIC), Maximize y (HC50)
    x = np.array([1.0, 2.0, 2.0, 3.0])
    y = np.array([2.0, 3.0, 1.5, 1.0])
    layers = pareto_layers(x, y)
    assert list(layers) == [0, 0, 1, 2]


if __name__ == "__main__":
    test_charge_responds_to_terminal_caps()
    test_impute_and_scale_no_eval_leakage()
    test_pareto_layers()
    test_modification_pairs_tie_guard()
    print("ALL_UNIT_TESTS_PASSED")
