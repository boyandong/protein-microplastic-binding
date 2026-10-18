"""Meaningful guards for the frozen proxy experiment and random-head refusal."""
import json
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from sequence_ps_prepare import freeze


def test_frozen_artifact_cannot_be_replaced(tmp_path):
    path = tmp_path / "frozen.json"
    freeze(path, {"labels": [1, 0]})
    freeze(path, {"labels": [1, 0]})
    with pytest.raises(ValueError):
        freeze(path, {"labels": [0, 1]})
    assert json.loads(path.read_text())["labels"] == [1, 0]


def test_proxy_is_not_particle_probability_or_blind_test():
    protocol = json.loads((ROOT / "config/sequence_ps_v1.json").read_text())
    assert protocol["challenge_status"] == "retrospective_known_positive_not_blind"
    assert protocol["endpoint"] == "PS_phage_selection_vs_weak_controls"
    assert protocol["challenge_cannot_override_failed_proxy_gate"] is True
    assert protocol["classification_threshold"] == 0.5


def test_random_head_refused_and_task_has_real_gradients():
    python = Path("D:/moringa-venv/Scripts/python.exe")
    if not python.exists():
        pytest.skip("Optional isolated PyTorch interpreter unavailable")
    script = '''import sys;sys.path.insert(0,"src")
import torch
from psbinder.product.sequence_model import SequenceHead
torch.manual_seed(0)
m=SequenceHead(480);x=torch.randn(4,480);y=torch.tensor([0.,1.,0.,1.])
try:
 m.predict(x)
except RuntimeError:
 pass
else:
 raise AssertionError("Random task head exposed a score")
loss=torch.nn.functional.binary_cross_entropy_with_logits(m(x),y);loss.backward()
assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
assert any(p.grad.abs().sum()>0 for p in m.parameters())
'''
    result = subprocess.run([str(python), "-B", "-c", script], cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
    assert result.returncode == 0, result.stderr
