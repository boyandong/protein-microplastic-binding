"""Read-only public source retrieval; no model scoring or training."""
from pathlib import Path
import urllib.request
import xml.etree.ElementTree as ET
import json
import hashlib
import zipfile
import io

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data/customer_sources/ps_experimental_20261016'

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for pmc in ('PMC12442031', 'PMC13482935'):
        url = f'https://www.ebi.ac.uk/europepmc/webservices/rest/{pmc}/fullTextXML'
        path = OUT / f'{pmc}.xml'
        if not path.exists():
            with urllib.request.urlopen(url, timeout=45) as response:
                raw = response.read()
            ET.fromstring(raw)
            path.write_bytes(raw)
        root = ET.fromstring(path.read_bytes())
        lines = []
        for el in root.iter():
            if el.tag in ('article-title', 'p', 'table', 'caption', 'supplementary-material'):
                lines.append(' '.join(''.join(el.itertext()).split()))
        (OUT / f'{pmc}.txt').write_text('\n\n'.join(lines), encoding='utf-8')
        print(json.dumps(dict(pmc=pmc, url=url, bytes=path.stat().st_size,
                             sha256=hashlib.sha256(path.read_bytes()).hexdigest())))
    for pmc in ('PMC12442031', 'PMC13482935'):
        path = OUT / f'{pmc}_supplement.zip'
        if path.exists():
            continue
        url = f'https://www.ebi.ac.uk/europepmc/webservices/rest/{pmc}/supplementaryFiles'
        try:
            with urllib.request.urlopen(url, timeout=45) as response:
                raw = response.read()
            archive = zipfile.ZipFile(io.BytesIO(raw))
            path.write_bytes(raw)
            for item in archive.infolist():
                if not item.is_dir():
                    (OUT / (pmc + '_' + Path(item.filename).name)).write_bytes(archive.read(item))
            print(json.dumps(dict(pmc=pmc, supplementary_files=archive.namelist())))
        except Exception as exc:
            print(json.dumps(dict(pmc=pmc, supplementary_status=type(exc).__name__, detail=str(exc))))

if __name__ == '__main__':
    main()
