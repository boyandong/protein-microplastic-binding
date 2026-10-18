"""Prepare and score unmeasured exploratory PS12mers; no experiments or fitting."""
from pathlib import Path
from collections import Counter
import hashlib
import json
import sys
import csv
import itertools
import math

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'tools'),str(ROOT/'src')]
from pepbd_delta_prepare import digest,freeze
from pepbd_local_scale import group_sequences,exposed_sequences

RUN=ROOT/'outputs/ps_exploratory_panel/run01'
LEARN=ROOT/'outputs/pepbd_local_scale/run01'
CFG=ROOT/'config/ps_exploratory_panel_v1.json'
DOC=ROOT/'docs/product/PS_EXPLORATORY_PANEL_PROTOCOL.md'

def priority(value,seed):return hashlib.sha256(f'{seed}|{value}'.encode()).hexdigest()

def supported(seq,cfg):
    return len(seq)==12 and len(set(seq))>=cfg['minimum_distinct_residues'] and max(len(list(g)) for _,g in itertools.groupby(seq))<=cfg['maximum_same_residue_run']

def percentiles(values):
    import numpy as np
    from scipy.stats import rankdata
    return (rankdata(values,method='average')-.5)/len(values)

def prepare():
    import numpy as np
    if RUN.exists():raise ValueError('Panel already prepared; no new candidate search after scoring')
    cfg=json.loads(CFG.read_text());rng=np.random.default_rng(cfg['random_seed'])
    alphabet=list(cfg['alphabet']);queries=[];seen=set();compositions=set()
    for family in range(cfg['composition_families']):
        while True:
            seq=''.join(rng.choice(alphabet,12));composition=''.join(sorted(seq))
            if supported(seq,cfg) and composition not in compositions:break
        permutations=[seq]
        while len(permutations)<cfg['permutations_per_family']:
            perm=''.join(rng.permutation(list(seq)))
            if perm not in permutations and perm not in seen and supported(perm,cfg):permutations.append(perm)
        compositions.add(composition)
        for v,perm in enumerate(permutations):
            assert perm not in seen;seen.add(perm)
            queries.append(dict(id=f'F{family+1:03d}_v{v}',family=f'F{family+1:03d}',sequence=perm,label='unmeasured_unknown'))
    references=set();source_paths=[LEARN/'inputs.json',ROOT/'outputs/pepbd_delta_pilot/run01/inputs.json',
        ROOT/'outputs/sequence_ps_v1/run01/inputs.json',ROOT/'outputs/pepbd_literature_challenge/run01/panel.json',
        ROOT/'outputs/ps_experimental_validation/run01/manifest.json']
    for path in source_paths:references.update(exposed_sequences(json.loads(path.read_text())))
    groups,_=group_sequences(list(references)+[r['sequence'] for r in queries])
    forbidden={groups[s] for s in references}
    bad_families={r['family'] for r in queries if groups[r['sequence']] in forbidden}
    eligible=[r for r in queries if r['family'] not in bad_families]
    random=[];families=set()
    for row in sorted(eligible,key=lambda r:priority(r['id'],cfg['random_seed']+1)):
        if row['family'] not in families:random.append(row['id']);families.add(row['family'])
        if len(random)==cfg['random_slots']:break
    assert len(random)==2
    previous=json.loads((LEARN/'fits_complete.json').read_text())
    checkpoints={name:sha for name,sha in previous['checkpoints'].items()}
    assert all(digest(LEARN/name)==sha for name,sha in checkpoints.items())
    pre=json.loads((LEARN/'preparation_started.json').read_text())
    encoder=ROOT/'cache/huggingface/hub/models--facebook--esm2_t12_35M_UR50D/snapshots/6fbf070e65b0b7291e7bbcd451118c216cff79d8'
    assert digest(encoder/'model.safetensors')==pre['encoder_sha256']
    assert digest(LEARN/'normalisation.npz')==pre['scaler_sha256']
    RUN.mkdir(parents=True)
    freeze(RUN/'panel_manifest.json',dict(protocol=cfg,queries=queries,eligible_ids=[r['id'] for r in eligible],
        excluded_families=sorted(bad_families),preinference_random_ids=random,
        reference_sequences=sorted(references),reference_sources={str(p.relative_to(ROOT)):digest(p) for p in source_paths},
        checkpoints=checkpoints,baselines={f'ridge_{n}.json':digest(LEARN/f'ridge_{n}.json') for n in [1000,10000,100000]},
        scaler_sha256=pre['scaler_sha256'],encoder_sha256=pre['encoder_sha256'],encoder_path=str(encoder.relative_to(ROOT)),
        config_sha256=digest(CFG),protocol_sha256=digest(DOC),runner_sha256=digest(Path(__file__)),
        model_source_sha256=digest(ROOT/'src/psbinder/product/pepbd_delta_model.py'),
        labels_available=False,pool_generated_before_inference=True))
    protected={}
    for folder in ['pepbd_local_scale','pepbd_delta_pilot','pepbd_material_capacity','pepbd_literature_challenge','pepbd_c0_inference','ps_experimental_validation']:
        for path in (ROOT/'outputs'/folder/'run01').rglob('*'):
            if path.is_file():protected[str(path.relative_to(ROOT))]=digest(path)
    protected['outputs/stage1f/b3/submissions/drive_status.json']=digest(ROOT/'outputs/stage1f/b3/submissions/drive_status.json')
    freeze(RUN/'protected_before.json',protected)
    (RUN/'runner_snapshot.py').write_bytes(Path(__file__).read_bytes());(RUN/'protocol_snapshot.md').write_bytes(DOC.read_bytes())
    print(json.dumps(dict(frozen=True,generated=len(queries),eligible=len(eligible),excluded_families=len(bad_families),random=random)))

def checked():
    m=json.loads((RUN/'panel_manifest.json').read_text())
    assert digest(Path(__file__))==m['runner_sha256'] and digest(DOC)==m['protocol_sha256'] and digest(CFG)==m['config_sha256']
    assert digest(LEARN/'normalisation.npz')==m['scaler_sha256']
    assert digest(ROOT/'src/psbinder/product/pepbd_delta_model.py')==m['model_source_sha256']
    assert all(digest(LEARN/n)==h for n,h in m['checkpoints'].items())
    assert all(digest(LEARN/n)==h for n,h in m['baselines'].items())
    assert digest(ROOT/m['encoder_path']/'model.safetensors')==m['encoder_sha256']
    assert all(digest(ROOT/n)==h for n,h in m['reference_sources'].items())
    return m

def select(m,scores,seed_matrix,ridge):
    import numpy as np
    eligible=m['eligible_ids'];ids=[r['id'] for r in m['queries']];index={name:i for i,name in enumerate(ids)}
    rows={r['id']:r for r in m['queries']};cfg=m['protocol']
    ranks=percentiles(np.array([scores[index[name]] for name in eligible]))
    rranks=percentiles(np.array([ridge[index[name]] for name in eligible]))
    seed_ranks=np.stack([percentiles(seed_scores[[index[name] for name in eligible]]) for seed_scores in seed_matrix])
    local={name:i for i,name in enumerate(eligible)};selected=[]
    used={rows[name]['family'] for name in m['preinference_random_ids']}
    high=[]
    for name in sorted(eligible,key=lambda x:(scores[index[x]],x)):
        row=rows[name];j=local[name]
        if row['family'] in used or not np.all(seed_ranks[:,j]<=.25):continue
        if any(sum(a!=b for a,b in zip(row['sequence'],rows[p]['sequence']))<cfg['priority_pairwise_minimum_Hamming'] for p in high):continue
        high.append(name);used.add(row['family'])
        if len(high)==cfg['priority_slots']:break
    for i,name in enumerate(high):selected.append(dict(slot=f'A{i+1}',id=name,role='priority_recommendation',paired_to=None))
    for i,name in enumerate(high[:cfg['matched_permutation_slots']]):
        pool=[r['id'] for r in m['queries'] if r['family']==rows[name]['family'] and r['id']!=name]
        control=max(pool,key=lambda q:(scores[index[q]],q))
        selected.append(dict(slot=f'B{i+1}',id=control,role='same_composition_order_control_unmeasured',paired_to=f'A{i+1}'))
    for i,name in enumerate(m['preinference_random_ids']):selected.append(dict(slot=f'R{i+1}',id=name,role='preinference_random_exploration',paired_to=None))
    remaining=[name for name in eligible if rows[name]['family'] not in used]
    disagreement=max(remaining,key=lambda q:(ranks[local[q]]-rranks[local[q]],q))
    selected.append(dict(slot='D1',id=disagreement,role='composition_vs_ESM_disagreement',paired_to=None))
    result=[]
    for s in selected:
        name=s['id'];row=rows[name];j=index[name];k=local[name];seq=row['sequence']
        result.append({**s,**row,'ESM_PS_proxy':float(scores[j]),'seed_scores':seed_matrix[:,j].tolist(),
            'pool_fraction_rank_lower_better':float(ranks[k]),'seed_fraction_ranks':seed_ranks[:,k].tolist(),
            'composition_ridge_proxy':float(ridge[j]),'ridge_fraction_rank_lower_better':float(rranks[k]),
            'aromatic_fraction':sum(seq.count(a) for a in 'FWY')/12,
            'KR_minus_DE_count':sum(seq.count(a) for a in 'KR')-sum(seq.count(a) for a in 'DE'),
            'charge_note':'residue_count_proxy_not_pH_specific_charge_or_zeta',
            'chemical_construct':cfg['proposed_construct'],'measured_binding':None})
    return result

def run():
    import numpy as np
    import torch
    from transformers import AutoTokenizer,AutoModel
    from safetensors.torch import load_file
    from psbinder.product.pepbd_delta_model import InteractionHead
    from pepbd_local_scale import fractions
    m=checked()
    if (RUN/'started.json').exists():raise ValueError('Inference already started; do not repeat candidate selection')
    freeze(RUN/'started.json',dict(manifest_sha256=digest(RUN/'panel_manifest.json'),no_fitting=True,all_candidates_unmeasured=True))
    tokenizer=AutoTokenizer.from_pretrained(ROOT/m['encoder_path'],local_files_only=True)
    encoder=AutoModel.from_pretrained(ROOT/m['encoder_path'],local_files_only=True,add_pooling_layer=False)
    encoder.eval().requires_grad_(False);torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    raw=[]
    with torch.inference_mode():
        for offset in range(0,len(m['queries']),128):
            seqs=[r['sequence'] for r in m['queries'][offset:offset+128]]
            token=tokenizer(seqs,return_tensors='pt');hidden=encoder(**token).last_hidden_state[:,1:-1]
            assert hidden.shape[1:]==(12,480)
            raw.extend(hidden.mean(1).numpy())
    raw=np.asarray(raw,dtype=np.float32);scale=np.load(LEARN/'normalisation.npz')
    X=((raw-scale['feature_mean'])/scale['feature_std'])[:,None,:]
    np.savez_compressed(RUN/'features.npz',raw_mean=raw,normalised_mean=X)
    scores={};baseline_scores={};comp=np.array([fractions(r['sequence']) for r in m['queries']])
    for n in [1000,10000,100000]:
        predictions=[]
        for seed in [0,1,2]:
            model=InteractionHead(material_dim=16);model.load_state_dict(load_file(LEARN/f'n{n}_seed{seed}.safetensors'));model.task_trained=True
            predictions.append(model.predict(torch.tensor(X),torch.full((len(X),),2,dtype=torch.long)).numpy())
        scores[str(n)]=np.stack(predictions)
        baseline=json.loads((LEARN/f'ridge_{n}.json').read_text())['PS']
        baseline_scores[str(n)]=comp@np.array(baseline['coefficient'])+baseline['intercept']
    np.savez_compressed(RUN/'predictions.npz',**{f'n{n}':p for n,p in scores.items()},**{f'ridge_{n}':p for n,p in baseline_scores.items()})
    selected=select(m,scores['100000'].mean(0),scores['100000'],baseline_scores['100000'])
    index={r['id']:i for i,r in enumerate(m['queries'])}
    for row in selected:
        row['smaller_model_diagnostics']={n:float(scores[n][:,index[row['id']]].mean()) for n in ['1000','10000']}
    freeze(RUN/'selected_panel.json',dict(protocol_id=m['protocol']['protocol_id'],candidates=selected,
        candidate_count=len(selected),priority_count=sum(r['role']=='priority_recommendation' for r in selected),
        scope='unmeasured_exploratory12mer_PS_panel_not_full_protein_or_adsorption_validation',
        predictions_sha256=digest(RUN/'predictions.npz'),manifest_sha256=digest(RUN/'panel_manifest.json'),
        no_training=True,probability_or_hit_rate=None,wet_experiments_performed=False,peptides_ordered=False))
    with (RUN/'candidate_panel.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.writer(f);writer.writerow(['slot','sequence','role','paired_to','PS_proxy_lower_better','pool_fraction_rank_lower_better','ridge_fraction_rank_lower_better','measured_binding'])
        for r in selected:writer.writerow([r['slot'],r['sequence'],r['role'],r['paired_to'],r['ESM_PS_proxy'],r['pool_fraction_rank_lower_better'],r['ridge_fraction_rank_lower_better'],'UNKNOWN'])
    (RUN/'candidate_panel.fasta').write_text(''.join(f'>{r["slot"]}|{r["role"]}|unmeasured\n{r["sequence"]}\n' for r in selected))
    print(json.dumps(selected,ensure_ascii=False,indent=2))

if __name__=='__main__':{'prepare':prepare,'run':run}[sys.argv[1]]()
