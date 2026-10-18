"""Frozen, small retrospective PS check. No network training or phenotype fitting."""
from pathlib import Path
import sys
import json
import itertools
import math
import hashlib
import platform
import subprocess
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'tools'))
from pepbd_delta_prepare import digest, freeze

RUN = ROOT / 'outputs/ps_experimental_validation/run01'
SOURCES = ROOT / 'data/customer_sources/ps_experimental_20261016'
CAP = ROOT / 'outputs/pepbd_material_capacity/run01'
OLD = ROOT / 'outputs/pepbd_delta_pilot/run01'
DOC = ROOT / 'docs/product/PS_EXPERIMENTAL_VALIDATION_PROTOCOL.md'
ALPHABET = 'ACDEFGHIKLMNPQRSTVWY'
EPS = 1e-6


def sequences(value):
    if isinstance(value, dict):
        if isinstance(value.get('sequence'), str):
            yield value['sequence']
        for item in value.values():
            yield from sequences(item)
    elif isinstance(value, list):
        for item in value:
            yield from sequences(item)


def prepare():
    if RUN.exists():
        raise ValueError('Run exists; frozen protocol prohibits automatic retries')
    import torch
    import numpy as np
    import transformers
    old = json.loads((OLD / 'inputs.json').read_text())
    from pepbd_delta_run import inputs
    inputs(OLD)  # verifies four original raw workbooks and the old protocol
    cap = json.loads((CAP / 'results.json').read_text())
    previous = json.loads((ROOT / 'outputs/pepbd_literature_challenge/run01/panel.json').read_text())
    enc = json.loads((OLD / 'encoding_manifest.json').read_text())
    encoder = ROOT / 'cache/huggingface/hub/models--facebook--esm2_t12_35M_UR50D/snapshots' / enc['revision']
    assert digest(encoder / 'model.safetensors') == enc['weights_sha256']
    assert digest(OLD / 'features.npz') == enc['features_sha256']
    assert digest(OLD / 'inputs.json') == enc['inputs_sha256']
    assert cap['selected_dimension'] == 16
    checkpoints = {f'dim16_seed{s}.safetensors': cap['checkpoint_sha256'][f'dim16_seed{s}.safetensors'] for s in range(3)}
    assert all(digest(CAP / name) == sha for name, sha in checkpoints.items())
    condition = dict(polymer='PS', form='flat_coupon_not_particle', surface='70percent_ethanol_cleaned',
        solvent='ddH2O', peptide_mg_per_mL=0.5, volume_uL=50, contact_min=10,
        temperature='room_temperature_numeric_unknown', pH=None, ionic_strength=None,
        wash='DI_water_40rpm', endpoint='fluorescence_fraction_remaining_after_15min_wash',
        label='C_terminal_FAM_not_encoded', molarity='not_equalized', source_figure='6')
    entries = [
        ('S3', 'TSNPRLFNYTQSYVF', 'higher_retention', 'primary', None),
        ('S5', 'DTRLGSYPRFLPIVF', 'higher_retention', 'primary', None),
        ('S10', 'PHLRPIYSTWPVNFY', 'lower_retention', 'primary', None),
        ('LS2', 'RIIIRRIRR', 'higher_retention', 'secondary_previously_scored', 'PS19_6'),
        ('LS6', 'LPPWKHKTSGVA', 'higher_retention', 'secondary_previously_scored', 'PEBP_LPPWKHKTSGVA'),
        ('S7', 'FDQSRVRLLFPMVSN', 'lower_retention_uncertain_fluorophore', 'sensitivity_only', None),
    ]
    rows = []
    prior = {q['sequence'] for q in previous['queries']}
    prior_other = set(sequences(json.loads((ROOT / 'outputs/sequence_ps_v1/run01/inputs.json').read_text())))
    for name, seq, label, role, alias in entries:
        row = dict(id=name, sequence=seq, sequence_basis='manual_transcription_original_Figure3B',
            sequence_length=len(seq), construct='free_peptide_with_C_terminal_FAM',
            exact_residues=True, exact_chemical_construct_represented=False,
            source='PMC12442031', doi='10.1039/d5ra02983j', label=label,
            label_basis='author_free_peptide_description_and_Figure6_not_pixel_regression',
            label_is_absolute_nonbinder=False, role=role, conditions=condition,
            previous_alias=alias, previously_scored_in_literature=seq in prior,
            exact_previous_sequence_ps_exposure=seq in prior_other,
            exact_task_head_train_overlap=any(r['sequence'] == seq and r['split'] == 'train' for r in old['records']),
            exact_any_pilot_overlap=any(r['sequence'] == seq for r in old['records']),
            foundation_pretraining_novelty='not_audited', family='unassigned_no_claim_of_homology_independence',
            limitation='FAM omitted; 12mer simulation to 15mer/9mer transfer; C/P effects absent from training')
        if role == 'primary':
            assert len(seq) == 15 and seq not in prior and seq not in prior_other
        if name == 'S7':
            row['exclusion_reason'] = 'unusually_bright_FAM_and_on_off_cell_discrepancy_discussed_by_authors'
        rows.append(row)
    wt = next(c['sequence'] for c in previous['candidates'] if c['id'] == 'LCI_WT')
    ta = next(c['sequence'] for c in previous['candidates'] if c['id'] == 'TA2_mature')
    def mutate(seq, positions):
        seq = list(seq)
        for pos in positions:
            assert seq[pos-1] == 'Y'
            seq[pos-1] = 'E'
        return ''.join(seq)
    for family, seq, positions, reduced, endpoint in [
        ('LCI', wt, [29,30], 67, 'QCM_D_retained_frequency_shift_not_equilibrium_KD'),
        ('TA2', ta, [16,38], 74, 'eGFP_fusion_fluorescence_not_core_peptide_affinity')]:
        for name, sequence in [(family+'_WT', seq), (family+'_YYEE', mutate(seq, positions))]:
            rows.append(dict(id=name, sequence=sequence, sequence_length=len(sequence),
                sequence_basis='reference_mature_core_plus_named_substitutions_not_experimental_full_construct',
                source='PMC13482935', doi='10.1002/advs.77104', family=family,
                role='core_only_supplementary_direction_diagnostic',
                label='stronger_WT' if name.endswith('WT') else 'reduced_binding_variant_not_nonbinder',
                reported_reduction_percent=reduced if name.endswith('YYEE') else None,
                exact_experimental_construct=False,
                construct='tag_free_recombinant_peptide_cleavage_termini_unverified' if family=='LCI' else 'eGFP_fusion_not_reconstructed',
                conditions=dict(polymer='PS', form='spin_coated_QCM_sensor' if family=='LCI' else 'PS_fluorescence_assay',
                    endpoint=endpoint, buffer='50mM_MOPS_pH7.9' if family=='LCI' else 'not_fully_resolved',
                    concentration_uM=5 if family=='LCI' else None, binding_min=15 if family=='LCI' else None,
                    wash='at_least_1h_or_plateau' if family=='LCI' else 'not_fully_resolved'),
                previously_scored_in_literature=sequence in prior,
                exact_task_head_train_overlap=any(r['sequence']==sequence and r['split']=='train' for r in old['records']),
                foundation_pretraining_novelty='not_audited',
                exclusion_from_primary='full_construct_unverified_and_WT_previously_exposed'))
    excluded = [
        dict(id='MAPS_D_on_cell', source='PMC12442031', sequences=[r['id'] for r in rows[:6]],
             reason='whole_cell_His_variable_GS_autotransporter_construct_not_free_peptide; expression_and_shear_confounding; apparent_Figure3_table_graph_S7_discrepancy'),
        dict(id='MAPS_D_Figure3_on_cell', source='PMC12442031', reason='not_combined_with_free_peptide_Figure6; no_numeric_on_cell_ranking'),
        dict(id='MacHis_WT_and_7_YE_variants', source='PMC13482935', sequence=None,
             endpoint='QCM_D_PS_films', reason='exact_sequence_not_in_body_supporting_docx_unavailable; mutation_names_cannot_define_sequence'),
        dict(id='LCIM3_TA2_M1_M2_PS19_6_PS23_KD_panel', source='PMC12558382', sequence=None,
             reason='prior_audit_construct_repeat_and_TA2_name_ambiguities_unresolved; not_fresh'),
        dict(id='old_13_literature_cores', source='outputs/pepbd_literature_challenge/run01/panel.json',
             reason='previously_scored_retrospective_panel_not_new_utility_test'),
        dict(id='old_130_shuffles', sequence=None, reason='not_experimentally_measured_no_negative_labels'),
        dict(id='C0HKC5', sequence=None, reason='user_confirmed_1um_PS_adsorption_known_positive_query_construct_not_reconfirmed_no_rescoring'),
        dict(id='HCV_256_peptides_1995', source='https://pubmed.ncbi.nlm.nih.gov/7590923/', sequence=None,
             reason='abstract_only_irradiated_PS_240of256_adsorbed; no_exact_per_sequence_matched_labels'),
        dict(id='PS_CRET_stent_2011', source='https://pmc.ncbi.nlm.nih.gov/articles/PMC3064855/', sequence='FFSFFFPASAWGSSGSSGKCRRETAWAC',
             reason='biotin_and_disulfide_construct; apparent_ELISA_EC50_not_common_free_FAM_retention; no_weak_15mer_panel'),
    ]
    RUN.mkdir(parents=True)
    freeze(RUN/'manifest.json', dict(protocol_id='PS-EXPERIMENTAL-01', date='2026-10-16',
        retrospective=True, predictions_inspected=False, rows=rows, excluded=excluded,
        primary=dict(ids=['S3','S5','S10'], stronger=['S3','S5'], weaker=['S10'], budgets=[1,2]),
        secondary=dict(ids=['S3','S5','S10','LS2','LS6'], stronger=['S3','S5','LS2','LS6'], budgets=[1,2,3]),
        sensitivity=dict(ids=['S3','S5','S10','LS2','LS6','S7'], stronger=['S3','S5','LS2','LS6'], budgets=[1,2,3]),
        supplementary_pairs=[['LCI_WT','LCI_YYEE'],['TA2_WT','TA2_YYEE']],
        independent_studies=1, primary_independent_studies=1,
        sequence_file_mismatch='body_calls_all_six_15mers_but_Figure3B_LS2_is9_LS6_is12; primary_three_are15',
        raw_replicates_available=False, no_numeric_bar_digitization=True,
        particle_utility_gate_eligible=False, inference_source='old_frozen_capacity16',
        checkpoint_sha256=checkpoints, scaler_sha256=digest(CAP/'normalisation.npz'),
        encoder_path=str(encoder.relative_to(ROOT)), encoder_sha256=enc['weights_sha256'],
        encoder_config_sha256={p.name:digest(p) for p in sorted(encoder.iterdir()) if p.is_file() and p.name != 'model.safetensors'},
        old_inputs_sha256=digest(OLD/'inputs.json'), source_sha256={p.name:digest(p) for p in SOURCES.iterdir() if p.is_file()},
        source_urls={pmc:f'https://www.ebi.ac.uk/europepmc/webservices/rest/{pmc}/fullTextXML' for pmc in ['PMC12442031','PMC13482935']},
        supplement_status={'PMC12442031':'retrieved_with_figures_PDF_and_GenBank_zip','PMC13482935':'read_timeout_supporting_docx_not_retrieved'},
        protocol_sha256=digest(DOC), runner_sha256=digest(Path(__file__)),
        model_source_sha256=digest(ROOT/'src/psbinder/product/pepbd_delta_model.py'),
        ridge=dict(alpha=1.0, features='raw20_fractions_no_std_division', material='PS', split='train_only',
                   C_P_coefficients='zero_no_training_evidence', phenotype_used=False),
        tie_tolerance=EPS, seeds=[0,1,2], no_network_training=True))
    protected = {}
    for directory in ['outputs/pepbd_material_capacity/run01','outputs/pepbd_delta_pilot/run01',
                      'outputs/pepbd_literature_challenge/run01','outputs/pepbd_c0_inference/run01']:
        for path in (ROOT/directory).rglob('*'):
            if path.is_file(): protected[str(path.relative_to(ROOT))]=digest(path)
    protected['outputs/stage1f/b3/submissions/drive_status.json']=digest(ROOT/'outputs/stage1f/b3/submissions/drive_status.json')
    freeze(RUN/'preflight.json', dict(utc=datetime.now(timezone.utc).isoformat(), python=sys.executable,
        python_version=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
        transformers=transformers.__version__, CUDA=torch.cuda.is_available(), device='cpu',
        git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        git_status=subprocess.check_output(['git','status','--short'],cwd=ROOT,text=True),
        protected_artifacts=protected, no_remote_work_started=True))
    (RUN/'runner_snapshot.py').write_bytes(Path(__file__).read_bytes())
    (RUN/'protocol_snapshot.md').write_bytes(DOC.read_bytes())
    print(json.dumps(dict(status='FROZEN_BEFORE_FIT_AND_INFERENCE', queries=len(rows), primary=3)))


def check_frozen():
    manifest=json.loads((RUN/'manifest.json').read_text())
    assert digest(DOC)==manifest['protocol_sha256']
    assert digest(Path(__file__))==manifest['runner_sha256']
    assert digest(ROOT/'src/psbinder/product/pepbd_delta_model.py')==manifest['model_source_sha256']
    assert digest(CAP/'normalisation.npz')==manifest['scaler_sha256']
    assert digest(OLD/'inputs.json')==manifest['old_inputs_sha256']
    assert all(digest(CAP/n)==h for n,h in manifest['checkpoint_sha256'].items())
    assert all(digest(SOURCES/n)==h for n,h in manifest['source_sha256'].items())
    encoder=ROOT/manifest['encoder_path']
    assert digest(encoder/'model.safetensors')==manifest['encoder_sha256']
    assert all(digest(encoder/n)==h for n,h in manifest['encoder_config_sha256'].items())
    return manifest


def composition(seq):
    return [seq.count(aa)/len(seq) for aa in ALPHABET]


def fit_baseline():
    import numpy as np
    data=json.loads((OLD/'inputs.json').read_text())
    # Filter before constructing targets; neither val nor test labels enter this fit.
    train=[r for r in data['records'] if r['split']=='train' and r['material']=='PS']
    X=np.asarray([composition(r['sequence']) for r in train],dtype=np.float64)
    scale=np.load(CAP/'normalisation.npz')
    Y=(np.asarray([r['target'] for r in train])-float(scale['target_mean'][2]))/float(scale['target_std'][2])
    mean=X.mean(0); target_mean=Y.mean()
    coefficient=np.linalg.solve((X-mean).T@(X-mean)+np.eye(20),(X-mean).T@(Y-target_mean))
    coefficient[[ALPHABET.index('C'),ALPHABET.index('P')]]=0
    intercept=float(target_mean-mean@coefficient)
    assert all('C' not in r['sequence'] and 'P' not in r['sequence'] for r in train)
    return dict(alphabet=ALPHABET, coefficient=coefficient.tolist(), intercept=intercept,
        alpha=1.0, feature_mean=mean.tolist(), train_ids=[r['id'] for r in train],
        train_count=len(train), all_rows_PS_train=True, target_material_index=2,
        unsupported_residues=['C','P'], raw_frequency_features=True, scaler_replaced=False)


def orders(ids, scores):
    ordered=sorted(ids,key=lambda name:(scores[name],name))
    blocks=[]
    for name in ordered:
        if not blocks or scores[name]-scores[blocks[-1][0]]>EPS: blocks.append([name])
        else: blocks[-1].append(name)
    for perms in itertools.product(*(list(itertools.permutations(block)) for block in blocks)):
        yield tuple(itertools.chain.from_iterable(perms))


def panel_metrics(panel, score):
    ids=panel['ids']; strong=set(panel['stronger'])
    rankings=list(orders(ids,score))
    out={}
    for k in panel['budgets']:
        counts=[len(set(order[:k])&strong) for order in rankings]
        hits=sum(counts)/len(counts)
        subsets=list(itertools.combinations(ids,k))
        random_counts=[len(set(subset)&strong) for subset in subsets]
        random_mean=sum(random_counts)/len(random_counts)
        distribution={str(h):random_counts.count(h)/len(random_counts) for h in sorted(set(random_counts))}
        out[str(k)]=dict(expected_hits_ties_averaged=hits, precision=hits/k, strong_recall=hits/len(strong),
            expected_wasted_tests=k-hits, gain_over_random_hits=hits-random_mean,
            random_expected_hits=random_mean, random_precision=random_mean/k,
            random_strong_recall=random_mean/len(strong), random_hit_distribution=distribution,
            random_probability_at_least_this_many_hits=sum(v for h,v in distribution.items() if int(h)>=hits-EPS))
    return dict(ranking_blocks_representative=list(rankings[0]), tied_orderings=len(rankings), budgets=out)


def evaluate(manifest, scores, seed_scores):
    out={name:{model:panel_metrics(manifest[name],value) for model,value in scores.items()}
         for name in ('primary','secondary','sensitivity')}
    pairs=[['S3','S10'],['S5','S10']]+manifest['supplementary_pairs']
    directions=[]
    for stronger,weaker in pairs:
        entry=dict(stronger=stronger,weaker=weaker,primary=stronger in ('S3','S5'),models={})
        for model,value in scores.items():
            delta=value[stronger]-value[weaker]
            entry['models'][model]=dict(stronger_minus_weaker=delta,direction_credit=0.5 if abs(delta)<=EPS else float(delta<0))
        entry['ESM_seed_differences']=[float(row[stronger]-row[weaker]) for row in seed_scores]
        directions.append(entry)
    return dict(panels=out,directions=directions,protocol_id=manifest['protocol_id'],
        primary_independent_studies=1, primary_candidate_count=3,
        calibrated_probability=False, absolute_negative_labels=False,
        independent_particle_utility_passed=False, verdict='EVIDENCE_INSUFFICIENT_FOR_PARTICLE_TEST_SAVINGS',
        retrospective=True, model_search=False)


def run():
    import numpy as np
    import torch
    from transformers import AutoTokenizer,AutoModel
    from safetensors.torch import load_file
    from psbinder.product.pepbd_delta_model import InteractionHead
    manifest=check_frozen()
    if (RUN/'started.json').exists(): raise ValueError('Already started; no automatic retries')
    freeze(RUN/'started.json',dict(utc=datetime.now(timezone.utc).isoformat(),manifest_sha256=digest(RUN/'manifest.json'),
                                 protocol_sha256=digest(DOC),fit_only_PS_training=True))
    baseline=fit_baseline()
    freeze(RUN/'composition_ridge.json',baseline)
    torch.set_num_threads(4);torch.manual_seed(0);torch.use_deterministic_algorithms(True)
    tokenizer=AutoTokenizer.from_pretrained(ROOT/manifest['encoder_path'],local_files_only=True)
    encoder,loading=AutoModel.from_pretrained(ROOT/manifest['encoder_path'],local_files_only=True,
        add_pooling_layer=False,output_loading_info=True)
    assert not loading.get('missing_keys') and not loading.get('mismatched_keys')
    encoder.eval().requires_grad_(False)
    seqs=[r['sequence'] for r in manifest['rows']]
    tokens=tokenizer(seqs,padding=True,return_special_tokens_mask=True,return_tensors='pt')
    special=tokens.pop('special_tokens_mask').bool()
    with torch.inference_mode(): hidden=encoder(**tokens).last_hidden_state.numpy()
    scale=np.load(CAP/'normalisation.npz'); features=[]
    for i,seq in enumerate(seqs):
        residues=hidden[i][~special[i].numpy() & tokens['attention_mask'][i].numpy().astype(bool)]
        assert residues.shape==(len(seq),480)
        features.append(((residues-scale['feature_mean'])/scale['feature_std']).mean(0))
    X=np.asarray(features,dtype=np.float32)[:,None,:]
    np.savez_compressed(RUN/'features.npz',mean_normalised_ESM=X)
    pred=[]
    for seed in range(3):
        model=InteractionHead(material_dim=16)
        model.load_state_dict(load_file(CAP/f'dim16_seed{seed}.safetensors'));model.task_trained=True
        pred.append(model.predict(torch.tensor(X),torch.full((len(X),),2,dtype=torch.long)).numpy())
    pred=np.stack(pred);assert np.isfinite(pred).all()
    np.savez_compressed(RUN/'predictions.npz',PS_seed_scores=pred)
    ids=[r['id'] for r in manifest['rows']]
    comp=np.asarray([composition(seq) for seq in seqs])
    ridge=comp@np.asarray(baseline['coefficient'])+baseline['intercept']
    scores=dict(ESM=dict(zip(ids,map(float,pred.mean(0)))),
                composition_ridge=dict(zip(ids,map(float,ridge))),
                aromatic_fraction={name:-sum(seq.count(aa) for aa in 'FWY')/len(seq) for name,seq in zip(ids,seqs)},
                material_only={name:0.0 for name in ids})
    freeze(RUN/'scores.json',scores)
    result=evaluate(manifest,scores,[dict(zip(ids,row)) for row in pred])
    result['manifest_sha256']=digest(RUN/'manifest.json')
    result['scores_sha256']=digest(RUN/'scores.json')
    freeze(RUN/'results.json',result)
    print(json.dumps(dict(scores=scores,primary=result['panels']['primary'],directions=result['directions']),indent=2))


def verify():
    import numpy as np
    import torch
    from safetensors.torch import load_file
    from psbinder.product.pepbd_delta_model import InteractionHead
    manifest=check_frozen(); result=json.loads((RUN/'results.json').read_text())
    scores=json.loads((RUN/'scores.json').read_text())
    assert digest(RUN/'manifest.json')==result['manifest_sha256']
    assert digest(RUN/'scores.json')==result['scores_sha256']
    X=np.load(RUN/'features.npz')['mean_normalised_ESM']
    pred=np.load(RUN/'predictions.npz')['PS_seed_scores']
    torch.set_num_threads(4); replay=[]
    for seed in range(3):
        model=InteractionHead(material_dim=16)
        model.load_state_dict(load_file(CAP/f'dim16_seed{seed}.safetensors'));model.task_trained=True
        replay.append(model.predict(torch.tensor(X),torch.full((len(X),),2,dtype=torch.long)).numpy())
    maximum=float(np.max(np.abs(pred-np.stack(replay))));assert maximum<1e-6
    baseline=json.loads((RUN/'composition_ridge.json').read_text())
    # Independently solve the intercept-augmented normal equations, train PS only.
    data=json.loads((OLD/'inputs.json').read_text())
    train=[r for r in data['records'] if r['split']=='train' and r['material']=='PS']
    A=np.asarray([composition(r['sequence'])+[1.0] for r in train])
    scale=np.load(CAP/'normalisation.npz')
    y=(np.asarray([r['target'] for r in train])-float(scale['target_mean'][2]))/float(scale['target_std'][2])
    penalty=np.diag([1.0]*20+[0.0])
    beta=np.linalg.solve(A.T@A+penalty,A.T@y)
    assert np.allclose(beta[:-1],baseline['coefficient'],atol=1e-10)
    assert abs(beta[-1]-baseline['intercept'])<1e-10
    assert baseline['train_ids']==[r['id'] for r in train]
    ids=[r['id'] for r in manifest['rows']]
    for i,row in enumerate(manifest['rows']):
        assert abs(scores['ESM'][row['id']]-pred[:,i].mean())<1e-6
        assert abs(scores['composition_ridge'][row['id']]-(np.array(composition(row['sequence'])+[1.0])@beta))<1e-10
    recomputed=evaluate(manifest,scores,[dict(zip(ids,row)) for row in pred])
    assert recomputed['panels']==result['panels'] and recomputed['directions']==result['directions']
    # Analytic hypergeometric expectation plus full tie-order marginal inclusion.
    for name in ('primary','secondary','sensitivity'):
        panel=manifest[name]; n=len(panel['ids']); positives=set(panel['stronger']); m=len(positives)
        for model,values in scores.items():
            for k in panel['budgets']:
                report=result['panels'][name][model]['budgets'][str(k)]
                assert abs(report['random_expected_hits']-k*m/n)<1e-12
                expectation=0.0
                for candidate in positives:
                    value=values[candidate]
                    # Dataset scores have exact ties only; no tolerance-boundary ambiguity.
                    before=sum(values[q]<value-EPS for q in panel['ids'])
                    tied=sum(abs(values[q]-value)<=EPS for q in panel['ids'])
                    expectation+=max(0,min(tied,k-before))/tied
                assert abs(expectation-report['expected_hits_ties_averaged'])<1e-12
                for hits,prob in report['random_hit_distribution'].items():
                    h=int(hits)
                    analytic=math.comb(m,h)*math.comb(n-m,k-h)/math.comb(n,k)
                    assert abs(analytic-prob)<1e-12
    pre=json.loads((RUN/'preflight.json').read_text())
    changed=[p for p,h in pre['protected_artifacts'].items() if digest(ROOT/p)!=h]
    historic=json.loads((ROOT/'docs/product/research_snapshot.json').read_text())
    changed_history=[p for p,h in historic['files'].items() if digest(ROOT/p)!=h]
    assert not changed and not changed_history
    freeze(RUN/'verification.json',dict(status='PASS',checkpoint_max_error=maximum,
        independent_ridge_normal_equation_replay=True,independent_hypergeometric_and_tie_metrics=True,
        protected_existing_artifacts_checked=len(pre['protected_artifacts']),protected_changed=changed,
        historical_files_checked=len(historic['files']),historical_changed=changed_history,
        results_sha256=digest(RUN/'results.json'),features_sha256=digest(RUN/'features.npz'),
        predictions_sha256=digest(RUN/'predictions.npz'),all_fixed_three_seeds=True,
        scientific_particle_utility_pass=False))
    print(json.dumps(dict(status='PASS',checkpoint_max_error=maximum,protected=len(pre['protected_artifacts']),historic=len(historic['files']))))


if __name__=='__main__':
    {'prepare':prepare,'run':run,'verify':verify}[sys.argv[1]]()
