"""Reference identity audit only; never scores or changes the C0 query."""
from pathlib import Path
from urllib.request import urlopen,Request
import difflib,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'tools'))
from pepbd_delta_prepare import digest,freeze

def main():
    run=ROOT/'outputs/c0_reference_identity/run01'
    if run.exists():raise ValueError('Identity audit exists; do not overwrite')
    source=ROOT/'inputs/query_001.fasta';run.mkdir(parents=True)
    url='https://rest.uniprot.org/uniprotkb/C0HKC5.json'
    freeze(run/'started.json',dict(protocol='C0-REFERENCE-IDENTITY-01',question='Does repository104aa match official C0HKC5 reference, and what remains unknown about the assay construct?',
        authorisation='autonomous follow-up source/applicability audit',url=url,query_sha256=digest(source),runner_sha256=digest(Path(__file__)),
        no_prediction_or_sequence_replacement=True,experimental_construct_cannot_be_verified_from_reference_alone=True))
    path=ROOT/'data/customer_sources/protein_domain_20261017/C0HKC5.json'
    if not path.exists():
        with urlopen(Request(url,headers={'User-Agent':'Moringa-research/1.0'}),timeout=60) as response:content=response.read()
        path.write_bytes(content)
    data=json.loads(path.read_text());assert data['primaryAccession']=='C0HKC5'
    query=''.join(l.strip() for l in source.read_text().splitlines() if not l.startswith('>'));reference=data['sequence']['value']
    features=[f for f in data.get('features',[]) if f['type'] in ['Chain','Signal','Propeptide','Peptide']]
    matches=[];at=reference.find(query)
    while at>=0:matches.append([at+1,at+len(query)]);at=reference.find(query,at+1)
    record=dict(query_length=len(query),reference_length=len(reference),exact_full_reference_match=query==reference,
        exact_reference_substring_coordinates=matches,processing_features=features,entry_type=data['entryType'],
        protein_description=data.get('proteinDescription'),organism=data.get('organism'),sequence_version=data['entryAudit']['sequenceVersion'],
        source_url=url,source_sha256=digest(path),query_sha256=digest(source),experimental_construct_status='UNCONFIRMED',
        experimental_binding_status='user_reported_positive_not_newly_tested',no_score_computed=True)
    if not matches and query!=reference:
        matcher=difflib.SequenceMatcher(None,query,reference,autojunk=False)
        record['sequence_matcher_similarity_diagnostic']=matcher.ratio();record['matching_blocks']=[list(b) for b in matcher.get_matching_blocks()]
    freeze(run/'results.json',record)
    assert digest(source)==json.loads((run/'started.json').read_text())['query_sha256']
    freeze(run/'verification.json',dict(status='PASS',official_accession_checked=True,exact_sequence_comparison=True,
        original_query_unchanged=True,no_prediction=True,results_sha256=digest(run/'results.json')))
    print(json.dumps(record),flush=True)

if __name__=='__main__':main()
