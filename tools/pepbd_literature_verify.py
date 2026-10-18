"""Read-only inference replay plus explicitly post-hoc frozen composition diagnostic."""
from pathlib import Path
from collections import Counter
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'tools'))
from pepbd_delta_prepare import digest, freeze


def main():
    import numpy as np
    import torch
    from safetensors.torch import load_file
    from transformers import AutoModel, AutoTokenizer
    from psbinder.product.pepbd_delta_model import InteractionHead
    run = ROOT / 'outputs/pepbd_literature_challenge/run01'
    capacity = ROOT / 'outputs/pepbd_material_capacity/run01'
    old = ROOT / 'outputs/pepbd_delta_pilot/run01'
    panel = json.loads((run / 'panel.json').read_text())
    results = json.loads((run / 'results.json').read_text())
    assert digest(run / 'panel.json') == results['panel_sha256']
    assert digest(run / 'predictions.npz') == results['predictions_sha256']
    assert digest(ROOT / 'src/psbinder/product/pepbd_delta_model.py') == panel['model_sha256']
    assert digest(capacity / 'normalisation.npz') == panel['normalisation_sha256']
    for filename, sha in panel['checkpoint_sha256'].items():
        assert digest(capacity / filename) == sha
    for filename, sha in panel['source_sha256'].items():
        assert digest(ROOT / 'data/customer_sources/literature_challenge_20261016' / filename) == sha
    queries = panel['queries']
    ids = {q['id']:i for i,q in enumerate(queries)}
    assert len(queries) == 143 and len(panel['candidates']) == 13
    for c in panel['candidates']:
        controls = [q for q in queries if q['parent'] == c['id'] and q['role'].startswith('unlabelled')]
        assert len(controls) == 10 and all(Counter(q['sequence']) == Counter(c['sequence']) for q in controls)
    X = np.load(run / 'features.npz')['mean_normalised_ESM']
    recorded = np.load(run / 'predictions.npz')['standardised_proxy_scores']
    assert X.shape == (143,1,480) and np.isfinite(X).all()
    torch.set_num_threads(4)
    replay = []
    for seed in (0,1,2):
        model = InteractionHead(material_dim=16)
        model.load_state_dict(load_file(capacity / f'dim16_seed{seed}.safetensors'))
        model.task_trained=True
        replay.append(np.stack([model.predict(torch.tensor(X),torch.full((len(X),),m,dtype=torch.long)).numpy() for m in range(4)],axis=1))
    maximum=float(np.max(np.abs(np.stack(replay)-recorded)))
    assert maximum < 1e-6
    materials=['PE','PP','PS','PET']
    for c in results['comparisons']:
        a,b,m=ids[c['stronger']],ids[c['weaker']],materials.index(c['material'])
        difference=recorded[:,a,m]-recorded[:,b,m]
        assert np.allclose(difference,c['seed_differences'],atol=1e-6)
        assert bool(difference.mean()<0)==c['direction_agrees']
    # Re-encode four different lengths/orderings, with padding, independently of saved features.
    path=ROOT/'cache/huggingface/hub/models--facebook--esm2_t12_35M_UR50D/snapshots/6fbf070e65b0b7291e7bbcd451118c216cff79d8'
    tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True)
    encoder=AutoModel.from_pretrained(path,local_files_only=True,add_pooling_layer=False)
    encoder.eval().requires_grad_(False)
    selected=[ids[k] for k in ('LCI_WT','PSBP_HWGMWSY','PB_TUP','PS23_shuffle0')]
    encoded=tokenizer([queries[i]['sequence'] for i in selected],padding=True,return_special_tokens_mask=True,return_tensors='pt')
    special=encoded.pop('special_tokens_mask').bool()
    with torch.inference_mode(): hidden=encoder(**encoded).last_hidden_state.numpy()
    scale=np.load(capacity/'normalisation.npz')
    check=[]
    for j,i in enumerate(selected):
        residues=hidden[j][~special[j].numpy() & encoded['attention_mask'][j].numpy().astype(bool)]
        assert len(residues)==len(queries[i]['sequence'])
        check.append(((residues-scale['feature_mean'])/scale['feature_std']).mean(0))
    encoding_error=float(np.max(np.abs(np.asarray(check)-X[selected,0])))
    assert encoding_error < 1e-4
    # New diagnostic declared after main results; no fitting, model selection, or primary metric changes.
    freeze(run/'posthoc_composition_started.json',dict(main_results_sha256=digest(run/'results.json'),
        intent='existing_frozen_A_composition8_three_seed_comparison_no_search_no_training',
        runner_sha256=digest(Path(__file__)),comparison_is_posthoc=True))
    old_results=json.loads((old/'results.json').read_text())
    aa=np.asarray([[q['sequence'].count(c)/len(q['sequence']) for c in 'ACDEFGHIKLMNPQRSTVWY'] for q in queries],dtype=np.float32)[:,None,:]
    aa_scale=np.load(old/'normalisation.npz')
    aa=(aa-aa_scale['aa_mean'])/aa_scale['aa_std']
    baseline=[]
    hashes={}
    for seed in (0,1,2):
        filename=f'composition_absolute_seed{seed}.safetensors'
        hashes[filename]=digest(old/filename)
        assert hashes[filename]==old_results['checkpoint_sha256'][filename]
        model=InteractionHead(input_dim=20,material_dim=8)
        model.load_state_dict(load_file(old/filename));model.task_trained=True
        baseline.append(np.stack([model.predict(torch.tensor(aa),torch.full((len(aa),),m,dtype=torch.long)).numpy() for m in range(4)],axis=1))
    baseline=np.stack(baseline)
    np.savez_compressed(run/'posthoc_composition_predictions.npz',scores=baseline)
    comparisons=[]
    for c in panel['comparisons']:
        a,b,m=ids[c['stronger']],ids[c['weaker']],materials.index(c['material'])
        difference=baseline[:,a,m]-baseline[:,b,m]
        comparisons.append(dict(id=c['id'],difference=float(difference.mean()),
            seed_differences=difference.tolist(),direction_agrees=bool(difference.mean()<0)))
    freeze(run/'posthoc_composition.json',dict(comparisons=comparisons,
        descriptive_agreements=sum(c['direction_agrees'] for c in comparisons),
        checkpoint_sha256=hashes,posthoc=True,models_differ_in_material_dim=True,
        controlled_ESM_superiority_test=False,no_training=True))
    freeze(run/'verification.json',dict(status='PASS',checkpoint_prediction_max_error=maximum,
        ESM_reencoded_queries=4,ESM_feature_max_error=encoding_error,
        all_shuffles_composition_matched=True,all_primary_directions_recomputed=True,
        results_sha256=digest(run/'results.json'),features_sha256=digest(run/'features.npz'),
        baseline_agreements=sum(c['direction_agrees'] for c in comparisons)))
    print(json.dumps(dict(verified=True,ESM_agreements=results['descriptive_direction_agreements'],
                         composition_agreements=sum(c['direction_agrees'] for c in comparisons),
                         composition_comparisons=comparisons,encoding_error=encoding_error),indent=2))


if __name__=='__main__':main()
