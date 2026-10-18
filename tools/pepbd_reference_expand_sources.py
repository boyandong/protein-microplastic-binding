"""Retrieve public primary-source XML for expanded protein reference audits."""
from pathlib import Path
from urllib.request import urlopen,Request
import hashlib,json,sys,xml.etree.ElementTree as ET
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'data/customer_sources/protein_reference_expansion_20261017'

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    for pmc in sys.argv[1:] or ['PMC4551901']:
        url=f'https://www.ebi.ac.uk/europepmc/webservices/rest/{pmc}/fullTextXML';path=OUT/f'{pmc}.xml'
        if not path.exists():
            with urlopen(Request(url,headers={'User-Agent':'Moringa-research/1.0'}),timeout=45) as response:raw=response.read()
            ET.fromstring(raw);path.write_bytes(raw)
        root=ET.fromstring(path.read_bytes());lines=[]
        for e in root.iter():
            if e.tag in ['article-title','p','table-wrap','ref']:
                lines.append(' '.join(''.join(e.itertext()).split()))
        (OUT/f'{pmc}.txt').write_text('\n\n'.join(lines),encoding='utf-8')
        print(json.dumps(dict(pmc=pmc,url=url,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),bytes=path.stat().st_size)),flush=True)

def extras():
    OUT.mkdir(parents=True,exist_ok=True)
    sources={
        'Assarsson2016.html':'https://pubs.rsc.org/is/content/articlehtml/2016/ra/c6ra06175c',
        'Assarsson2016_SI.pdf':'https://www.rsc.org/suppdata/c6/ra/c6ra06175c/c6ra06175c1.pdf',
        'Nasir2015.html':'https://pubs.rsc.org/en/content/articlehtml/2015/nr/c5nr05360a',
        'Brzozowska_thesis.pdf':'https://edepot.wur.nl/140476',
        'Brzozowska2010.pdf':'https://d-nb.info/1193868289/34',
        **{f'{a}.json':f'https://rest.uniprot.org/uniprotkb/{a}.json' for a in ['P02768','P01012','P02754','P00915','P00918','P02633']}}
    for name,url in sources.items():
        path=OUT/name
        try:
            if not path.exists():
                with urlopen(Request(url,headers={'User-Agent':'Moringa-research/1.0'}),timeout=45) as response:raw=response.read(25_000_001)
                assert len(raw)<25_000_000
                if name.endswith('.pdf'):assert raw.startswith(b'%PDF')
                if name.endswith('.json'):json.loads(raw)
                if name.endswith('.html'):assert b'Human' in raw or b'human' in raw
                path.write_bytes(raw)
            print(json.dumps(dict(file=name,url=url,bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest())),flush=True)
        except Exception as e:print(json.dumps(dict(file=name,status='UNAVAILABLE',detail=str(e))),flush=True)

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8',errors='backslashreplace')
    extras() if '--extras' in sys.argv else main()
