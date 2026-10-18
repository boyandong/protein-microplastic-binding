"""Frozen empirical reference expansion; inference only, no fitting."""
from pathlib import Path
import itertools,json,sys,xml.etree.ElementTree as ET
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'tools'),str(ROOT/'src')]
from pepbd_delta_prepare import digest,freeze
import pepbd_followup as f
RUN=ROOT/'outputs/pepbd_reference_expansion/run01'
SOURCE=ROOT/'data/customer_sources/protein_reference_expansion_20261017'
CFG=ROOT/'config/pepbd_reference_expansion_v1.json'
DOC=ROOT/'docs/product/PEPBD_REFERENCE_EXPANSION_PROTOCOL.md'
OLD=f.PROTEIN

def mature(accession):
    data=json.loads((SOURCE/f'{accession}.json').read_text());assert data['primaryAccession']==accession
    chains=[a for a in data['features'] if a['type']=='Chain' and all(a['location'][p].get('modifier')=='EXACT' for p in ['start','end'])]
    assert len(chains)==1;chain=chains[0];a=chain['location']['start']['value'];b=chain['location']['end']['value']
    return data['sequence']['value'][a-1:b],dict(accession=accession,canonical_start=a,canonical_end=b,
        organism=data['organism']['scientificName'],source=str((SOURCE/f'{accession}.json').relative_to(ROOT)),sha256=digest(SOURCE/f'{accession}.json'))

def prepare():
    if RUN.exists():raise ValueError('Run exists; no query panel changes')
    RUN.mkdir(parents=True);cfg=json.loads(CFG.read_text());protected={}
    for folder in (ROOT/'outputs').iterdir():
        if folder.name.startswith(('pepbd_','ps_exploratory','ps_experimental','c0_reference','sequence_ps')) and folder!=RUN.parent:
            for p in folder.rglob('*'):
                if p.is_file():protected[str(p.relative_to(ROOT))]=digest(p)
    protected['outputs/stage1f/b3/submissions/drive_status.json']=digest(ROOT/'outputs/stage1f/b3/submissions/drive_status.json')
    files=[CFG,DOC,Path(__file__),ROOT/'tools/pepbd_followup.py',ROOT/'tools/pepbd_composition_control.py',ROOT/'src/psbinder/product/pepbd_delta_model.py',
        f.LEARN/'normalisation.npz',f.ENC/'model.safetensors',OLD/'inputs.json',OLD/'results.json',OLD/'predictions.npz']
    files+=list(SOURCE.glob('*.json'))+list(SOURCE.glob('*.pdf'))+[SOURCE/'PMC4551901.xml']
    for seed in (0,1,2):files.append(f.LEARN/f'n100000_seed{seed}.safetensors')
    freeze(RUN/'started.json',dict(config=cfg,frozen_files={str(p.relative_to(ROOT)):digest(p) for p in files},protected=protected,runner_python=sys.executable))
    for p,name in [(CFG,'config_snapshot.json'),(DOC,'protocol_snapshot.md'),(Path(__file__),'runner_snapshot.py')]:
        (RUN/name).write_bytes(p.read_bytes())
    old=json.loads((OLD/'inputs.json').read_text());refs=[dict(id=p['id'],sequence=p['sequence'],reuse_old=True,
        mapping=p,role='prior_reference_exposed') for p in old['proteins']]
    def add(id,seq,mapping,role='reference_based_assay_proxy'):
        assert set(seq)<=set('ACDEFGHIKLMNPQRSTVWY') and len(seq)>=12
        refs.append(dict(id=id,sequence=seq,mapping=mapping,role=role,reuse_old=False))
    for accession,id in [('P02768','HSA'),('P01012','OVA'),('P00915','HCAI'),('P02633','Calbindin_WT_reference')]:
        seq,mapping=mature(accession);add(id,seq,mapping,'clone_unresolved_reference_only' if accession=='P02633' else 'reference_based_assay_proxy')
    beta,mapping=mature('P02754');add('betaLG_B_reference',beta,mapping)
    data=json.loads((SOURCE/'P02754.json').read_text());aa=list(beta);variant_changes=[]
    for feature in data['features']:
        if feature['type']=='Natural variant' and feature.get('description')=='in variant A':
            canonical=feature['location']['start']['value'];i=canonical-mapping['canonical_start'];original=feature['alternativeSequence']['originalSequence'];change=feature['alternativeSequence']['alternativeSequences'][0]
            assert aa[i]==original;aa[i]=change;variant_changes.append(dict(canonical_position=canonical,original=original,alternative=change))
    assert len(variant_changes)==2;add('betaLG_A_reference',''.join(aa),dict(**mapping,variant_changes=variant_changes,assay='A_B_mixture_unspecified_fraction'))
    hca,mapping=mature('P00918');assert hca.count('C')==1;where=hca.index('C');pseudo=hca[:where]+'S'+hca[where+1:]
    add('HCAII_pseudoWT',pseudo,dict(**mapping,published_mutation='C206S',actual_mature_index_1based=where+1,
        numbering_discrepancy=True,reconstruction='soleCys_toSer_not_exact_clone_sequence'))
    add('trHCAII_pseudoWT',pseudo[17:],dict(**mapping,published_mutation='C206S',deletion='first17_mature_residues',
        numbering_discrepancy=True,reconstruction='pseudoWT_Nterminal_deletion_assumption'))
    add('HCAII_WT_diagnostic',hca,mapping,'construct_sensitivity_only_not_assayed_WT')
    queries=[]
    for p in refs:
        p['length']=len(p['sequence'])
        if p['reuse_old']:continue
        p['whole_index']=len(queries);queries.append(dict(protein=p['id'],kind='whole',sequence=p['sequence']))
        p['window_indices']=[];p['supported_window_indices']=[]
        for off in range(p['length']-11):
            s=p['sequence'][off:off+12];i=len(queries);p['window_indices'].append(i)
            if not(set(s)&set('CP')):p['supported_window_indices'].append(i)
            queries.append(dict(protein=p['id'],kind='window',offset_1based=off+1,sequence=s))
    observations=[]
    def obs(study,context,protein,value,error=None,endpoint='',status='numeric',**extra):
        observations.append(dict(study=study,context=context,protein=protein,value=value,error=error,endpoint=endpoint,status=status,**extra))
    # Values visually checked in the original article PDF Tables1/2.
    for ph,values in [(6.8,[(113,40),(81,10)]),(7.4,[(93,40),(43,5)]),(8.2,[(87,25),(37,4)])]:
        for id,(v,e) in zip(['HCAII_pseudoWT','HCAI'],values):obs('Assarsson2016',f'ITC_PSCOOH25nm_pH{ph}',id,v,e,'ITC_fitted_coverage_percent',source_table='Table2',ph=ph,size_nm=25)
    table1={25:[(122,10),(130,15),(64,8),(36,4),(59,18),(29,3)],41:[(120,10),(100,13),(38,6),(17,2),(52,15),(11,1)],
        92:[(120,10),(100,13),(39,5),(15,1),(17,5),(None,None)],114:[(117,10),(250,111),(50,6),(9,1),(18,5),(None,None)]}
    for size,values in table1.items():
        for (id,ph),(v,e) in zip(itertools.product(['HCAII_pseudoWT','trHCAII_pseudoWT','HCAI'],[7.4,8.2]),values):
            obs('Assarsson2016',f'activity_PSCOOH{size}nm_pH{ph}',id,v,e,'activity_model_derived_coverage_percent',
                status='missing_not_negative' if v is None else 'numeric',source_table='Table1',ph=ph,size_nm=size,
                author_flagged_outlier=(size==114 and ph==8.2 and id=='HCAII_pseudoWT'))
    for solvent,values,ph in [('NaCl50mM',[.46,1.12,.96,7.19],7.1),('phosphate50mM',[.79,.83,.69,1.33],7.7)]:
        for id,value in zip(['P00698','betaLG_mixture','P02769','fibrinogen_unmapped'],values):
            obs('Brzozowska2009',f'bare_PS_{solvent}',id,value,endpoint='plateau_adsorbed_mass_mg_m2',source_table='chapter2_Table4',
                ph=ph,concentration='protein_specific15_to75mg_L_plateau',eligible_for_sequence_comparison=id!='fibrinogen_unmapped')
    root=ET.parse(SOURCE/'PMC4551901.xml').getroot();table=next(t for t in root.iter('table-wrap') if t.attrib['id'].endswith('t002'))
    mapping={'Lysozyme':'P00698','HSA':'HSA','OVA':'OVA','CA-I':'HCAI','trCA-II':'trHCAII_pseudoWT','β-lactoglobulin':'betaLG_mixture','Calbindin':'Calbindin_WT_reference'}
    for tr in table.iter('tr'):
        cells=[''.join(c.itertext()).strip() for c in tr if c.tag in ['td','th']]
        if not cells or cells[0] not in mapping:continue
        assert len(cells)==7
        for surface,index in [('COOH',3),('NH2',6)]:
            supported=cells[index].startswith('Ads')
            obs('Nasir2015',f'PS_{surface}_HEPES10mM_pH7.4',mapping[cells[0]],None,endpoint='combined_fluorescence_DLS_adsorption_support',
                status='adsorption_supported' if supported else 'UNKNOWN_not_negative',reported_cell=cells[index],source_table='Table2',ph=7.4)
    freeze(RUN/'inputs.json',dict(references=refs,queries=queries,observations=observations,
        known_prior_pair='Shikiya2013 retained separately in outputs/pepbd_protein_external_direction/run01',
        source_provenance={'Assarsson2016':dict(url='https://pubs.rsc.org/is/content/articlehtml/2016/ra/c6ra06175c',pdf=str((SOURCE/'Assarsson2016.pdf').relative_to(ROOT)),visually_reviewed_pages=[4,5]),
            'Brzozowska2009':dict(url='https://edepot.wur.nl/140476',pdf=str((SOURCE/'Brzozowska_thesis.pdf').relative_to(ROOT)),visually_reviewed_pages=[44]),
            'Nasir2015':dict(url='https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0136687',xml=str((SOURCE/'PMC4551901.xml').relative_to(ROOT)))},
        no_new_adsorption_labels_for_C0=True))
    freeze(RUN/'prepared.json',dict(inputs_sha256=digest(RUN/'inputs.json'),reference_sequences=len(refs),new_reference_sequences=sum(not p['reuse_old'] for p in refs),new_queries=len(queries),observations=len(observations)))
    print(json.dumps(dict(frozen=True,references=len(refs),new_sequences=sum(not p['reuse_old'] for p in refs),observations=len(observations),queries=len(queries))),flush=True)

def checked():
    state=json.loads((RUN/'started.json').read_text());assert all(digest(ROOT/p)==h for p,h in state['frozen_files'].items())
    data=json.loads((RUN/'inputs.json').read_text());assert digest(RUN/'inputs.json')==json.loads((RUN/'prepared.json').read_text())['inputs_sha256']
    return data

def score():
    import numpy as np
    data=checked();raw=f.encode_sequences([q['sequence'] for q in data['queries']],RUN,batch=32);pred=f.predict(raw)
    np.savez_compressed(RUN/'predictions.npz',ESM=pred)
    previous=json.loads((OLD/'results.json').read_text());summary={}
    for p in data['references']:
        if p['reuse_old']:
            r=previous['proteins'][p['id']];summary[p['id']]=dict(scores=r['scores'],old_scores_reused=True,length=p['length'],noCP_windows=r['noCP_window_count'],all_windows=r['all_window_count']);continue
        whole=pred[:,p['whole_index']];windows=pred[:,p['window_indices']];supported=p['supported_window_indices']
        vv={'whole_sequence_mean':whole,'mean_all_stride1_isolated12mer_scores':windows.mean(1),
            'mean_noCP_isolated12mer_scores_diagnostic_only':pred[:,supported].mean(1) if supported else None}
        summary[p['id']]=dict(scores={n:dict(mean=float(v.mean()),per_seed=v.tolist()) if v is not None else None for n,v in vv.items()},
            old_scores_reused=False,length=p['length'],noCP_windows=len(supported),all_windows=windows.shape[1],mapping=p['mapping'],role=p['role'])
    freeze(RUN/'scores.json',dict(references=summary,features_sha256=digest(RUN/'features.npz'),predictions_sha256=digest(RUN/'predictions.npz'),inputs_sha256=digest(RUN/'inputs.json')))
    print('Frozen reference predictions complete',flush=True)

def evaluate():
    data=checked();summary=json.loads((RUN/'scores.json').read_text())['references'];groups={}
    for r in data['observations']:
        if r['status']=='numeric' and r.get('eligible_for_sequence_comparison',True):groups.setdefault((r['study'],r['context']),[]).append(r)
    def scores(id,view):
        ids=['betaLG_A_reference','betaLG_B_reference'] if id=='betaLG_mixture' else [id]
        return [summary[i]['scores'][view]['mean'] for i in ids]
    pairs=[]
    for (study,context),rows in groups.items():
        for a,b in itertools.combinations(rows,2):
            delta=a['value']-b['value'];views={}
            for view in next(iter(summary.values()))['scores']:
                aa=scores(a['protein'],view);bb=scores(b['protein'],view);dd=[x-y for x in aa for y in bb]
                if all(x<0 for x in dd):direction=1
                elif all(x>0 for x in dd):direction=-1
                else:direction=0
                views[view]=dict(a_score_range=[min(aa),max(aa)],b_score_range=[min(bb),max(bb)],
                    mixture_robust_direction=direction,mean_order_agreement=direction==(1 if delta>0 else -1) if direction and delta else None)
            nonoverlap=None
            if a['error'] is not None and b['error'] is not None:nonoverlap=abs(delta)>a['error']+b['error']
            pairs.append(dict(study=study,context=context,a=a['protein'],b=b['protein'],endpoint=a['endpoint'],
                observed_a_minus_b=delta,reported_error_ranges_nonoverlap=nonoverlap,
                author_flagged_outlier=a.get('author_flagged_outlier',False) or b.get('author_flagged_outlier',False),views=views))
    by={}
    for p in pairs:
        key=p['study']+'|'+p['endpoint'];by.setdefault(key,[]).append(p)
    report={}
    for key,pp in by.items():
        report[key]=dict(condition_comparisons=len(pp),unique_protein_contrasts=len({tuple(sorted([p['a'],p['b']])) for p in pp}),
            views={v:dict(agreements=sum(p['views'][v]['mean_order_agreement'] is True for p in pp),
                disagreements=sum(p['views'][v]['mean_order_agreement'] is False for p in pp),
                ambiguous=sum(p['views'][v]['mean_order_agreement'] is None for p in pp),
                error_range_separated_agreements=sum(p['reported_error_ranges_nonoverlap'] is True and p['views'][v]['mean_order_agreement'] is True for p in pp),
                error_range_separated_comparisons=sum(p['reported_error_ranges_nonoverlap'] is True for p in pp)) for v in next(iter(summary.values()))['scores']})
    screens=[r for r in data['observations'] if r['study']=='Nasir2015'];screen_report={}
    for context in sorted({r['context'] for r in screens}):
        rows=[r for r in screens if r['context']==context];ranked=sorted(rows,key=lambda r:sum(scores(r['protein'],'whole_sequence_mean'))/len(scores(r['protein'],'whole_sequence_mean')))
        screen_report[context]=[dict(protein=r['protein'],status=r['status'],score_range=scores(r['protein'],'whole_sequence_mean')) for r in ranked]
    changes=[]
    for contrast in {tuple(sorted([p['a'],p['b']])) for p in pairs if p['study']=='Brzozowska2009'}:
        pp=[p for p in pairs if p['study']=='Brzozowska2009' and tuple(sorted([p['a'],p['b']]))==contrast]
        dirs=[(p['observed_a_minus_b']>0) if p['a']==contrast[0] else (p['observed_a_minus_b']<0) for p in pp]
        if len(set(dirs))>1:changes.append(dict(contrast=list(contrast),contexts=[p['context'] for p in pp],sequence_only_score_cannot_reproduce_both=True))
    freeze(RUN/'results.json',dict(study_endpoint_summaries=report,pairs=pairs,qualitative_screening_rankings=screen_report,
        condition_direction_reversals=changes,references=len(summary),new_references=sum(not p['reuse_old'] for p in data['references']),
        scored_primary_studies=3,prior_Shikiya_pair_retained=True,condition_comparisons_not_independent_trials=True,
        no_pooled_accuracy_or_calibrated_adsorption=True,no_model_or_view_selection=True,
        scores_sha256=digest(RUN/'scores.json')))
    print(json.dumps(dict(study_summaries=report,reversals=changes)),flush=True)

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8',errors='backslashreplace');{'prepare':prepare,'score':score,'evaluate':evaluate}[sys.argv[1]]()
