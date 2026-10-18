"""Evaluate a same-condition observed protein direction against frozen scores."""
from pathlib import Path
import json,sys,xml.etree.ElementTree as ET
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'tools'))
from pepbd_delta_prepare import digest,freeze

def main():
    run=ROOT/'outputs/pepbd_protein_external_direction/run01'
    if run.exists():raise ValueError('External check exists; do not change chosen view or direction')
    cfg=ROOT/'config/pepbd_protein_external_direction_v1.json';source=ROOT/'data/customer_sources/shikiya2013.xml';prior=ROOT/'outputs/pepbd_protein_domain/run01/results.json';pv=ROOT/'outputs/pepbd_protein_domain/run01/verification.json'
    paths=[cfg,source,prior,pv,Path(__file__)];frozen={str(p.relative_to(ROOT)):digest(p) for p in paths};run.mkdir(parents=True)
    freeze(run/'started.json',dict(protocol=json.loads(cfg.read_text()),frozen_files=frozen,predictions_before_current_label_extraction=True,not_blind=True))
    root=ET.parse(source).getroot();paragraphs=[''.join(e.itertext()) for e in root.iter('p')]
    evidence=[p for p in paragraphs if 'complete binding of basic lysozyme' in p and '30%' in p]
    captions=[''.join(e.itertext()) for e in root.iter('caption')]
    shared=[p for p in paragraphs+captions if 'Lysozyme, ChT, and BSA' in p and '58' in p]
    assert len(evidence)==1 and shared
    # Store exact primary-source locators and hashes; do not invent numeric graph
    # extraction or treat complete binding as an exact measured100.000percent.
    freeze(run/'evidence_locators.json',dict(source_sha256=digest(source),
        discussion_paragraph_sha256=__import__('hashlib').sha256(evidence[0].encode()).hexdigest(),
        shared_conditions_text_sha256=[__import__('hashlib').sha256(s.encode()).hexdigest() for s in shared],
        direction_locator='Discussion paragraph beginning Nonspecific protein adsorption; Figure6B baseline',
        shared_condition_locator='Figure6 caption and adsorption methods; no additive baseline',
        observed_direction='lysozyme_over_BSA',numeric_absorption_values_digitised=False,
        same_initial_protein_mass_and_PS_area=True,assay_construct_exact_sequences_unknown=True))
    result=json.loads(prior.read_text());a=result['proteins']['P00698'];b=result['proteins']['P02769'];views={}
    for name in a['scores']:
        aa=a['scores'][name];bb=b['scores'][name]
        if aa is None or bb is None:views[name]=None;continue
        delta=aa['mean']-bb['mean']
        views[name]=dict(lysozyme_score=aa['mean'],BSA_score=bb['mean'],lysozyme_minus_BSA=delta,
            observed_lysozyme_favoured=True,predicted_lysozyme_favoured=delta<0,agreement=delta<0,
            per_seed_agreement=[x<y for x,y in zip(aa['per_seed'],bb['per_seed'])])
    primary=views['whole_sequence_mean'];assert primary is not None
    freeze(run/'results.json',dict(primary=primary,all_fixed_views=views,comparisons=1,
        primary_direction_agreement=int(primary['agreement']),
        interpretation='Reference-sequence frozen ensemble reverses this shared-condition observed direction; one retrospective pair cannot estimate general accuracy',
        source_previously_exposed=True,actual_assay_construct_not_confirmed=True,
        no_new_model_inference=True,no_C0_score_or_selection=True,no_model_or_view_rescue=True))
    assert all(digest(ROOT/p)==h for p,h in frozen.items())
    assert json.loads(pv.read_text())['status']=='PASS'
    freeze(run/'verification.json',dict(status='PASS',primary_prose_direction_and_shared_condition_locators=True,
        preexisting_scores_reused_without_inference=True,all_views_reported=True,original_files_unchanged=True,
        results_sha256=digest(run/'results.json')))
    print(json.dumps(dict(primary=primary,all_fixed_views=views)),flush=True)

if __name__=='__main__':main()
