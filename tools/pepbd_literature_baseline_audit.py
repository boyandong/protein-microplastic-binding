"""Explain the frozen composition baseline's tied out-of-domain predictions."""
from pathlib import Path
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
from pepbd_delta_prepare import freeze, digest


def main():
    import numpy as np
    run=ROOT/'outputs/pepbd_literature_challenge/run01'
    panel=json.loads((run/'panel.json').read_text())
    baseline=json.loads((run/'posthoc_composition.json').read_text())
    scale=np.load(ROOT/'outputs/pepbd_delta_pilot/run01/normalisation.npz')
    alphabet='ACDEFGHIKLMNPQRSTVWY'
    aa=np.asarray([[q['sequence'].count(c)/len(q['sequence']) for c in alphabet] for q in panel['queries']],dtype=np.float32)
    transformed=(aa-scale['aa_mean'])/scale['aa_std']
    extremes={q['id']:float(np.abs(transformed[i]).max()) for i,q in enumerate(panel['queries']) if q['role']=='literature_core'}
    ties=sum(abs(c['difference'])<=1e-8 for c in baseline['comparisons'])
    freeze(run/'baseline_interpretation.json',dict(
        baseline_report_sha256=digest(run/'posthoc_composition.json'),
        equal_prediction_comparisons=ties,opposite_direction_comparisons=sum(c['difference']>1e-8 for c in baseline['comparisons']),
        C_P_training_std={c:float(scale['aa_std'][alphabet.index(c)]) for c in 'CP'},
        maximum_abs_standardised_composition_per_candidate=extremes,
        conclusion='All five comparisons are ties, not five reversed directions. C/P were absent during fitting; training-only std floor1e-6 creates huge inputs for C/P-containing queries, consistent with downstream saturation. This extrapolation-invalid baseline cannot establish ESM superiority.',
        no_changes_to_frozen_models_scalers_or_main_results=True))
    print(json.dumps(dict(ties=ties,C_P_std={c:float(scale['aa_std'][alphabet.index(c)]) for c in 'CP'},
        max_abs_features=extremes),indent=2))


if __name__=='__main__':main()
