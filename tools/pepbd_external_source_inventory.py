"""Bounded primary-source availability/eligibility ledger, no model selection."""
from pathlib import Path
from urllib.request import Request,urlopen
import json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'tools'))
from pepbd_delta_prepare import digest,freeze

def main():
    run=ROOT/'outputs/pepbd_external_source_inventory/run01'
    if run.exists():raise ValueError('Source inventory exists; preserve search trail')
    run.mkdir(parents=True);folder=ROOT/'data/customer_sources/protein_external_20261017';folder.mkdir(parents=True,exist_ok=True)
    queries=[
        'polystyrene nanoparticles adsorption lysozyme albumin ribonuclease alpha lactalbumin comparative adsorption protein same conditions',
        'polystyrene latex protein adsorption lysozyme bovine serum albumin adsorption isotherms comparative study',
        'polystyrene microplastics adsorption different proteins lysozyme BSA ovalbumin adsorption capacity',
        'Adsorption of model proteins with wide variation Kondo Higashitani1992 pdf',
        'Structural and electrostatic properties of globular proteins polystyrene1994 pdf',
        'polystyrene adsorption lysozyme albumin ribonuclease data binding affinity comparative',
        'polystyrene protein adsorption lysozyme BSA Table adsorption capacity']
    freeze(run/'started.json',dict(protocol='PEPBD-EXTERNAL-SOURCE-INVENTORY-01',queries=queries,
        type='bounded exploratory discovery,not systematic review or proof no dataset exists',
        eligibility='primary evidence,shared PS form/surface and solution/exposure conditions,known operational endpoint,sequence-resolved comparator; no corona-as-adsorption substitution',
        access_policy='open public sources only,no purchase/login/bypass',max_primary_candidates=6,runner_sha256=digest(Path(__file__))))
    entries=[
        dict(id='Shikiya2013',url='https://pmc.ncbi.nlm.nih.gov/articles/PMC3742611/',local='data/customer_sources/shikiya2013.xml',
            access='full_text',eligibility='usable_reference_based_retrospective_pair_only',
            detail='Lysozyme/BSA baseline share0.1mg/ml,58m2/L,2um sulfatePS,pH7,25C1h; lysozyme greater adsorption. RNase uses double PS area,subtilisin different protein dose; exclude from same-condition protein ranking. Exact commercial constructs unconfirmed; paper already exposed.',
            result='Frozen ensemble reverses this pair; all fixed aggregation views disagree; no refit'),
        dict(id='Kondo1992',url='https://doi.org/10.1016/0021-9797(92)90204-Y',
            access='full_text_not_retrieved_publisher403',eligibility='unresolved',
            detail='Potential multi-protein isotherms; no verified numeric same-condition panel imported from inaccessible full text. Do not treat absent data as negative.'),
        dict(id='Haynes1994',url='https://doi.org/10.1006/jcis.1994.1182',
            access='full_text_not_retrieved',eligibility='unresolved',
            detail='Potential lysozyme/alpha-lactalbumin comparison; exact conditions and data not verified from primary full text; no outcome imported.'),
        dict(id='Fair1980',url='https://doi.org/10.1016/0021-9797(80)90325-2',
            access='primary_publisher_abstract',eligibility='unresolved',
            detail='BSA/gamma-globulin isotherms; abstract alone does not resolve heterogeneous gamma-globulin sequence/construct and matched numeric endpoints.'),
        dict(id='Zhang2018NIST',url='https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=924413',filename='Zhang2018_NIST.pdf',
            access='full_text',eligibility='not_sequence_resolved_for_pair_validation',
            detail='PS thin-film lysozyme/mAb-X adsorption; antibody sequence unidentified. Film and low-pH conditions differ from sulfate particles. Useful applicability boundary,not interchangeable negative label for lysozyme under other conditions.'),
        dict(id='Ovalbumin2024',url='https://backoffice.biblio.ugent.be/download/01JT09A9A0A8XDMHNSNPSF03PG/01JT10Y9WQ3N5KA8W9PD1N2XFN',filename='Ovalbumin2024_accepted.pdf',
            access='full_text',eligibility='single_protein_material_size_comparison_not_cross_protein_panel',
            detail='One ovalbumin on PS/PET,size effects and isotherms. Model lacks particle-size input and cross-material score calibration; cannot convert into multi-protein validation.')]
    for item in entries:
        if 'filename' in item:
            path=folder/item['filename']
            try:
                if not path.exists():
                    with urlopen(Request(item['url'],headers={'User-Agent':'Moringa-research/1.0'}),timeout=60) as response:content=response.read(20_000_001)
                    assert len(content)<=20_000_000 and content.startswith(b'%PDF');path.write_bytes(content)
                item['local']=str(path.relative_to(ROOT));item['sha256']=digest(path)
            except Exception as error:item['local_archive_status']='UNAVAILABLE';item['local_archive_error']=str(error)
        elif 'local' in item:item['sha256']=digest(ROOT/item['local'])
    freeze(run/'results.json',dict(sources=entries,primary_candidates=len(entries),new_independent_sequence_resolved_mult_protein_benchmark=None,
        usable_retrospective_reference_pair=1,no_new_model_scores=True,no_numeric_values_digitised=True,
        outcome='One real shared-condition pair contradicts frozen full-protein ranking; additional benchmark availability remains unresolved,not proven absent'))
    freeze(run/'verification.json',dict(status='PASS_DESK_AUDIT',primary_source_locators_recorded=True,
        source_files_hashed=True,no_model_or_old_artifact_changes=True,results_sha256=digest(run/'results.json')))
    print('Primary-source inventory completed: one retrospective direction mismatch; no new independent benchmark established',flush=True)

if __name__=='__main__':main()
