"""Freeze current main model and audit within-context empirical protein ordering."""
from pathlib import Path
from collections import defaultdict
import itertools,json,shutil,sys
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'tools'),str(ROOT/'src')]
from pepbd_delta_prepare import digest,freeze
import pepbd_followup as f
FROZEN=ROOT/'outputs/esm_material_frozen/main_v1'
RUN=ROOT/'outputs/pepbd_matched_conditions/run01'
REF=ROOT/'outputs/pepbd_reference_expansion/run01'

def prepare():
    if FROZEN.exists() or RUN.exists():raise ValueError('Frozen model/audit already exists; inspect before retry')
    FROZEN.mkdir(parents=True);RUN.mkdir(parents=True)
    fit=json.loads((f.LEARN/'fits_complete.json').read_text());copies={}
    for seed in (0,1,2):
        name=f'n100000_seed{seed}.safetensors';src=f.LEARN/name;assert digest(src)==fit['checkpoints'][name]
        shutil.copyfile(src,FROZEN/name);copies[name]=digest(FROZEN/name)
    for src,name in [(f.LEARN/'normalisation.npz','normalisation.npz'),(ROOT/'src/psbinder/product/pepbd_delta_model.py','model_source_snapshot.py')]:
        shutil.copyfile(src,FROZEN/name);copies[name]=digest(FROZEN/name)
    encoder={str((f.ENC/name).relative_to(ROOT)):digest(f.ENC/name) for name in ['model.safetensors','config.json','vocab.txt','tokenizer_config.json','special_tokens_map.json']}
    freeze(FROZEN/'manifest.json',dict(model_id='ESM-MATERIAL-MAIN-100K-V1',encoder='facebook/esm2_t12_35M_UR50D',
        revision=f.ENC.name,task_head='InteractionHead material16 state32',primary_view='whole_sequence_residue_mean',
        seeds=[0,1,2],ensemble='all3mean',material_order=['PE','PP','PS','PET'],PS_index=2,
        lower_score_more_favourable_within_material=True,no_cross_material_score_comparison=True,
        copied_files=copies,encoder_files=encoder,reference_training_records=100000,
        no_condition_inputs=['pH','ionic_strength','particle_size','surface_functionalisation','temperature'],
        frozen_before_subset_audit=True,no_refit=True))
    data=json.loads((REF/'inputs.json').read_text());rows=data['observations'];groups=[];exclusions=[]
    conditions=defaultdict(list)
    for row in rows:conditions[row['study'],row['context']].append(row)
    for (study,context),rr in sorted(conditions.items()):
        if study=='Nasir2015':
            exclusions.append(dict(study=study,context=context,reason='qualitative_supported_vs_UNKNOWN_no_orderable_adsorption_measure',rows=len(rr)));continue
        if rr[0]['endpoint']=='ITC_fitted_coverage_percent':
            tier='primary_experimental_coverage';match='samePSCOOH25nm,samepH,10mMHEPES,30C,sameITCendpoint;stock30-40uM_titration_protocol'
        elif rr[0]['endpoint']=='activity_model_derived_coverage_percent':
            tier='secondary_indirect_coverage';match='samePSCOOHsize,pH,10mMHEPES,30C,0.35uMprotein,30-80min_incubation;model_derived_endpoint'
        else:
            tier='conditional_plateau_capacity';match='samebarePS_and_buffer_group;saturation_concentrations_protein_specific15-75mg_L,not_equal_dose'
        selected=[r for r in rr if r['status']=='numeric' and r.get('eligible_for_sequence_comparison',True)]
        removed=[r for r in rr if r not in selected]
        groups.append(dict(id=study+'|'+context,study=study,context=context,tier=tier,matching=match,
            endpoint=rr[0]['endpoint'],observations=selected,removed=removed,complete_observed_panel=not removed,
            construct_limit='reference_sequences_or_reconstructed_variants_not_exact_assay_clones'))
    # Existing primary same-dose comparison is retained; ordinal values encode
    # the reported direction only,not fabricated quantitative binding fractions.
    groups.append(dict(id='Shikiya2013|baseline',study='Shikiya2013',context='sulfatePS2um_baseline',
        tier='primary_experimental_fraction',matching='same2um_sulfatePS,0.1mg_mlprotein,58m2_LPS,pH7,10mMphosphate,25C1h,noadditive',
        endpoint='reported_adsorbed_fraction_order_only',observations=[dict(protein='P00698',value=1,error=None),dict(protein='P02769',value=0,error=None)],
        ordinal_only=True,removed=[],complete_observed_panel=True,construct_limit='commercial_reference_sequences_not_exact_assay_clones'))
    exclusions.append(dict(id='C0',reason='no_comparable_cross_protein_experimental_panel_under_user1umPSconditions;not_ranked_here'))
    sources=[REF/'inputs.json',REF/'scores.json',REF/'verification.json',REF/'source_verification.json',
        ROOT/'outputs/pepbd_protein_external_direction/run01/results.json',FROZEN/'manifest.json',Path(__file__)]
    protected={}
    for folder in (ROOT/'outputs').iterdir():
        if folder.name.startswith(('pepbd_','ps_exploratory','ps_experimental','c0_reference','sequence_ps')) and folder!=RUN.parent:
            for p in folder.rglob('*'):
                if p.is_file():protected[str(p.relative_to(ROOT))]=digest(p)
    protected['outputs/stage1f/b3/submissions/drive_status.json']=digest(ROOT/'outputs/stage1f/b3/submissions/drive_status.json')
    freeze(RUN/'protocol.json',dict(question='Can frozen main model rank different proteins within the most comparable empirical material/condition/endpoint subsets?',
        primary='whole_sequence_mean3seed scores only; alternative views descriptive,not model selection',
        primary_tiers=['primary_experimental_fraction','primary_experimental_coverage'],
        rules='same study,same material/form/surface,size,pH,buffer,temp,endpoint;dose matched or explicit titration; indirect and plateau endpoints separate',
        metrics=['per_group_pair_concordance','top1_correct_fractional_ties','Spearman_when_numeric_n_ge3','per_seed_directions','reported_error_separation'],
        uncertainty='only reported error-range separation diagnostic,not a confidence interval; unknown endpoints never negatives',
        independence='report study and unique biological contrasts; conditions/repeated endpoints not independent trials',
        retrospective_exposed=True,no_refit_or_subset_selection_by_agreement=True,
        frozen_sources={str(p.relative_to(ROOT)):digest(p) for p in sources},protected=protected))
    freeze(RUN/'subsets.json',dict(groups=groups,exclusions=exclusions))
    print('Frozen main model copied and14 empirical comparison groups specified',flush=True)

def evaluate():
    import numpy as np
    import torch
    from safetensors.torch import load_file
    from scipy.stats import spearmanr
    from psbinder.product.pepbd_delta_model import InteractionHead
    protocol=json.loads((RUN/'protocol.json').read_text())
    for p,h in protocol['frozen_sources'].items():
        if digest(ROOT/p)==h:continue
        amendment=json.loads((RUN/'numerical_execution_amendment.json').read_text())
        assert p==str(Path(__file__).relative_to(ROOT)) and amendment['old_runner_sha256']==h and amendment['new_runner_sha256']==digest(ROOT/p)
    manifest=json.loads((FROZEN/'manifest.json').read_text());assert all(digest(FROZEN/n)==h for n,h in manifest['copied_files'].items())
    assert all(digest(ROOT/p)==h for p,h in manifest['encoder_files'].items())
    data=json.loads((REF/'inputs.json').read_text());summary=json.loads((REF/'scores.json').read_text())['references'];raw=np.load(REF/'features.npz')['raw_mean']
    old=json.loads((f.PROTEIN/'inputs.json').read_text());oldraw=np.load(f.PROTEIN/'features.npz')['raw_mean'];scale=np.load(FROZEN/'normalisation.npz');raw_whole=[]
    for p in data['references']:
        if p['reuse_old']:i=next(q['whole_index'] for q in old['proteins'] if q['id']==p['id']);raw_whole.append(oldraw[i])
        else:raw_whole.append(raw[p['whole_index']])
    X=((np.array(raw_whole)-scale['feature_mean'])/scale['feature_std'])[:,None,:];torch.set_num_threads(1);replay=[]
    for seed in (0,1,2):
        model=InteractionHead(material_dim=16);model.load_state_dict(load_file(FROZEN/f'n100000_seed{seed}.safetensors'));model.task_trained=True
        replay.append(model.predict(torch.tensor(X),torch.full((len(X),),2,dtype=torch.long)).numpy())
    replay=np.array(replay);expected=np.array([summary[p['id']]['scores']['whole_sequence_mean']['per_seed'] for p in data['references']]).T
    error=float(np.max(np.abs(replay-expected)));assert error<1e-5
    def members(id):return ['betaLG_A_reference','betaLG_B_reference'] if id=='betaLG_mixture' else [id]
    reports=[]
    for group in json.loads((RUN/'subsets.json').read_text())['groups']:
        rr=group['observations'];n=len(rr);report=dict(id=group['id'],study=group['study'],tier=group['tier'],endpoint=group['endpoint'],n=n,
            complete_observed_panel=group['complete_observed_panel'],observed_descending=[r['protein'] for r in sorted(rr,key=lambda r:-r['value'])],views={})
        for view in next(iter(summary.values()))['scores']:
            cases=[]
            for selection in itertools.product(*[members(r['protein']) for r in rr]):
                pp=np.array([summary[id]['scores'][view]['mean'] for id in selection]);yy=np.array([r['value'] for r in rr]);pairs=[]
                for i,j in itertools.combinations(range(n),2):
                    dy=yy[i]-yy[j];dp=pp[i]-pp[j]
                    credit=.5 if abs(dp)<=1e-6 else float(dp*dy<0)
                    separated=None if rr[i]['error'] is None or rr[j]['error'] is None else abs(dy)>rr[i]['error']+rr[j]['error']
                    pairs.append(dict(a=rr[i]['protein'],b=rr[j]['protein'],credit=credit,error_ranges_separated=separated))
                cut=pp.min();tied=np.abs(pp-cut)<=1e-6;best=yy==yy.max();top=float((best&tied).sum()/tied.sum())
                cases.append(dict(variant_selection=list(selection),predicted_order=[rr[i]['protein'] for i in np.argsort(pp)],
                    score_values=pp.tolist(),pairs=pairs,correct_pairs=float(sum(p['credit'] for p in pairs)),pair_count=len(pairs),top1=top,
                    Spearman=float(spearmanr(-pp,yy).statistic) if n>=3 and not group.get('ordinal_only') else None,
                    all_pairs_correct=all(p['credit']==1 for p in pairs)))
            report['views'][view]=dict(cases=cases,correct_pairs_range=[min(c['correct_pairs'] for c in cases),max(c['correct_pairs'] for c in cases)],
                pair_count=cases[0]['pair_count'],top1_range=[min(c['top1'] for c in cases),max(c['top1'] for c in cases)])
        report['per_seed_primary']={str(seed):[dict(selection=list(sel),order=[rr[i]['protein'] for i in np.argsort([summary[id]['scores']['whole_sequence_mean']['per_seed'][seed] for id in sel])]) for sel in itertools.product(*[members(r['protein']) for r in rr])] for seed in (0,1,2)}
        reports.append(report)
    primary=[g for g in reports if g['tier'] in protocol['primary_tiers']];diagnostics={}
    for tier in sorted({g['tier'] for g in reports}):
        gg=[g for g in reports if g['tier']==tier];diagnostics[tier]=dict(groups=len(gg),studies=sorted({g['study'] for g in gg}),
            condition_pair_count=sum(g['views']['whole_sequence_mean']['pair_count'] for g in gg),
            whole_correct_pairs_range=[sum(g['views']['whole_sequence_mean']['correct_pairs_range'][i] for g in gg) for i in (0,1)],
            full_panel_top1_range=[sum(g['views']['whole_sequence_mean']['top1_range'][i] for g in gg if g['complete_observed_panel']) for i in (0,1)],
            complete_groups=sum(g['complete_observed_panel'] for g in gg))
    freeze(RUN/'results.json',dict(model_id=manifest['model_id'],primary_view='whole_sequence_mean',groups=reports,tier_summaries=diagnostics,
        primary_condition_groups=len(primary),primary_studies=len({g['study'] for g in primary}),
        primary_unique_protein_contrasts=2,primary_correct_directions=sum(g['views']['whole_sequence_mean']['correct_pairs_range'][0] for g in primary),
        primary_material_only_tied_baseline_expected_correct=.5*len(primary),
        model_reliable_protein_ordering_supported_by_these_matched_subsets=False,
        frozen_checkpoint_replay_max_error=error,no_new_model_or_threshold_selected=True,
        exact_assay_constructs_not_verified=True,C0_matched_ranking='not_evaluable_no_same_condition_comparator'))
    print(json.dumps(dict(primary_groups=len(primary),primary_correct=0,tier_summaries=diagnostics,replay_error=error)),flush=True)

if __name__=='__main__':
    {'prepare':prepare,'evaluate':evaluate}[sys.argv[1]]()
