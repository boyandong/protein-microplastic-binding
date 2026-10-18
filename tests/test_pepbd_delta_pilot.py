"""Leakage, ambiguous-label and untrained-output guards for the simulation pilot."""
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from pepbd_delta_prepare import components, freeze, robust_pair


def test_mutation_components_are_global_and_transitive():
    a = "AAAAAAAAAAAA"
    b = "VVAAAAAAAAAA"
    c = "VVVVAAAAAAAA"
    separate = "WWWWWWWWWWWW"
    groups = components([a, b, c, a, separate])
    assert groups[a] == groups[b] == groups[c]
    assert groups[a] != groups[separate]


def test_ambiguous_score_ranges_are_not_mutation_labels():
    assert not robust_pair({'minimum': -5, 'maximum': 0}, {'minimum': -3, 'maximum': 2}, .1)
    assert robust_pair({'minimum': -5, 'maximum': -4}, {'minimum': -3, 'maximum': 2}, .1)
    assert not robust_pair({'minimum': -5, 'maximum': -4}, {'minimum': -3.95, 'maximum': 2}, .1)


def test_cannot_replace_frozen_pilot(tmp_path):
    path=tmp_path/'run.json'
    freeze(path,{'seed':0})
    with pytest.raises(ValueError):
        freeze(path,{'seed':1})


def test_conditional_head_refuses_random_outputs_and_has_gradients():
    python=Path('D:/moringa-venv/Scripts/python.exe')
    if not python.exists():
        pytest.skip('Optional isolated PyTorch runtime missing')
    script='''import sys;sys.path.insert(0,"src")
import torch
from psbinder.product.pepbd_delta_model import InteractionHead
torch.set_num_threads(1)
for global_encoder in [False,True]:
 m=InteractionHead(global_encoder=global_encoder);x=torch.randn(4,12,480);material=torch.arange(4)
 try: m.predict(x,material)
 except RuntimeError: pass
 else: raise AssertionError("Untrained output exposed")
 loss=(m(x,material)-torch.tensor([0.,1.,2.,3.])).square().mean();loss.backward()
 assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
 assert m.material.weight.grad.abs().sum()>0
'''
    result=subprocess.run([str(python),'-B','-c',script],cwd=ROOT,capture_output=True,text=True,encoding='utf-8')
    assert result.returncode==0,result.stderr
