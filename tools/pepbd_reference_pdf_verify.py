"""Independent literal PDF/XML table replay in bundled document environment."""
from pathlib import Path
import json,re,sys,xml.etree.ElementTree as ET
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'tools'))
from pepbd_delta_prepare import digest,freeze
RUN=ROOT/'outputs/pepbd_reference_expansion/run01';SOURCE=ROOT/'data/customer_sources/protein_reference_expansion_20261017'

def main():
    import pdfplumber
    data=json.loads((RUN/'inputs.json').read_text());rows=data['observations'];n=0
    pdf=pdfplumber.open(SOURCE/'Assarsson2016.pdf')
    t1=pdf.pages[3].crop((300,590,590,720)).extract_text();t2=pdf.pages[4].crop((25,330,300,445)).extract_text()
    for line in t1.splitlines():
        found=re.match(r'^(25|41|92|114)nm\s+(.*)',line)
        if not found:continue
        size=int(found[1]);values=[(int(a),int(b)) for a,b in re.findall(r'(\d+)\(cid:5\)(\d+)',found[2])]
        assert len(values)==(6 if size in (25,41) else 5)
        for i,(value,error) in enumerate(values):
            protein=['HCAII_pseudoWT','trHCAII_pseudoWT','HCAI'][i//2];ph=[7.4,8.2][i%2]
            r=next(r for r in rows if r['study']=='Assarsson2016' and r['source_table']=='Table1' and r['size_nm']==size and r['ph']==ph and r['protein']==protein)
            assert r['value']==value and r['error']==error;n+=1
    assert n==22
    missing=[r for r in rows if r['status']=='missing_not_negative'];assert len(missing)==2
    assert all(r['protein']=='HCAI' and r['ph']==8.2 and r['size_nm'] in [92,114] for r in missing)
    for line in t2.splitlines():
        found=re.match(r'^pH(6\.8|7\.4|8\.2)\s+(.*)',line)
        if not found:continue
        ph=float(found[1]);values=[(int(a),int(b)) for a,b in re.findall(r'(\d+)\(cid:5\)(\d+)',found[2])];assert len(values)==2
        for protein,(value,error) in zip(['HCAII_pseudoWT','HCAI'],values):
            r=next(r for r in rows if r['study']=='Assarsson2016' and r['source_table']=='Table2' and r['ph']==ph and r['protein']==protein)
            assert r['value']==value and r['error']==error;n+=1
    assert n==28
    thesis=pdfplumber.open(SOURCE/'Brzozowska_thesis.pdf');text=thesis.pages[43].extract_text()
    for label,protein in [('Lsz','P00698'),('β-lac','betaLG_mixture'),('BSA','P02769'),('Fib','fibrinogen_unmapped')]:
        line=next(line for line in text.splitlines() if re.match(r'^'+re.escape(label)+r'\s+[\d.]',line))
        values=re.findall(r'\d+\.\d+',line);assert len(values) in [3,4]
        # PS is the last two numeric columns, even where silica/phosphate is '-'.
        for context,value in zip(['bare_PS_NaCl50mM','bare_PS_phosphate50mM'],values[-2:]):
            r=next(r for r in rows if r['study']=='Brzozowska2009' and r['context']==context and r['protein']==protein)
            assert r['value']==float(value);n+=1
    assert n==36
    root=ET.parse(SOURCE/'PMC4551901.xml').getroot();table=next(t for t in root.iter('table-wrap') if t.attrib['id'].endswith('t002'))
    mapping={'Lysozyme':'P00698','HSA':'HSA','OVA':'OVA','CA-I':'HCAI','trCA-II':'trHCAII_pseudoWT','β-lactoglobulin':'betaLG_mixture','Calbindin':'Calbindin_WT_reference'}
    for tr in table.iter('tr'):
        cells=[''.join(c.itertext()).strip() for c in tr if c.tag in ['td','th']]
        if not cells or cells[0] not in mapping:continue
        for surface,index in [('COOH',3),('NH2',6)]:
            r=next(r for r in rows if r['study']=='Nasir2015' and r['protein']==mapping[cells[0]] and r['context'].startswith('PS_'+surface+'_'))
            assert r['status']==('adsorption_supported' if cells[index].startswith('Ads') else 'UNKNOWN_not_negative');n+=1
    assert n==50
    alltext=' '.join(''.join(root.itertext()).split());assert 'negative hit cannot be interpreted as a lack of interaction' in alltext
    assert sum(r['status']=='adsorption_supported' for r in rows)==7 and sum(r['status']=='UNKNOWN_not_negative' for r in rows)==7
    freeze(RUN/'source_verification.json',dict(status='PASS',numeric_or_qualitative_cells_verified=n,missing_cells_verified=2,
        original_PDF_table_coordinate_extraction=True,primary_XML_labels_checked=True,unknown_not_negative=True,
        visual_reviewed_PDF_pages={'Assarsson2016':[4,5],'Brzozowska_thesis':[44]},
        raw_table_extractions={'HCA_Table1':t1,'HCA_Table2':t2},
        source_PDF_sha256={p.name:digest(p) for p in [SOURCE/'Assarsson2016.pdf',SOURCE/'Brzozowska_thesis.pdf']},
        inputs_sha256=digest(RUN/'inputs.json'),verifier_sha256=digest(Path(__file__))))
    print('PASS primary-source tables:50 populated cells and2 missing cells; unknown labels retained',flush=True)

if __name__=='__main__':main()
