"""Independent singleton encoding audit for the already-frozen PS check."""
from pathlib import Path
import sys
import json

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
from pepbd_delta_prepare import digest,freeze

def main():
    import torch
    import numpy as np
    from transformers import AutoTokenizer,AutoModel
    run=ROOT/'outputs/ps_experimental_validation/run01'
    panel=json.loads((run/'manifest.json').read_text())
    ids=[r['id'] for r in panel['rows']]
    features=np.load(run/'features.npz')['mean_normalised_ESM']
    scale=np.load(ROOT/'outputs/pepbd_material_capacity/run01/normalisation.npz')
    tokenizer=AutoTokenizer.from_pretrained(ROOT/panel['encoder_path'],local_files_only=True)
    encoder=AutoModel.from_pretrained(ROOT/panel['encoder_path'],local_files_only=True,add_pooling_layer=False)
    encoder.eval().requires_grad_(False);torch.set_num_threads(4)
    errors={}
    for name in ['S3','S5','S10','TA2_YYEE']:
        i=ids.index(name);seq=panel['rows'][i]['sequence']
        batch=tokenizer(seq,return_tensors='pt')
        with torch.inference_mode(): hidden=encoder(**batch).last_hidden_state[0,1:-1].numpy()
        assert hidden.shape==(len(seq),480)
        value=((hidden-scale['feature_mean'])/scale['feature_std']).mean(0)
        errors[name]=float(np.max(np.abs(value-features[i,0])))
        assert errors[name]<1e-4
    freeze(run/'independent_encoding_verification.json',dict(status='PASS',singleton_no_padding=True,
        feature_max_abs_error=errors,manifest_sha256=digest(run/'manifest.json'),
        features_sha256=digest(run/'features.npz'),runner_sha256=digest(Path(__file__))))
    print(json.dumps(errors))

if __name__=='__main__':main()
