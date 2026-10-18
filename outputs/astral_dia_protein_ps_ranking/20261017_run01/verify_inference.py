from pathlib import Path
import json,sys,hashlib
import numpy as np
import torch
from transformers import AutoModel,AutoTokenizer
from safetensors.torch import load_file

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'src'))
from psbinder.product.pepbd_delta_model import InteractionHead
run=Path(__file__).parent;model_dir=ROOT/'outputs/esm_material_frozen/main_v1'
request=json.loads((run/'inputs.json').read_text(encoding='utf-8'))
ranking=json.loads((run/'rankings.json').read_text(encoding='utf-8'))
sequences=json.loads((run/'sequence_index.json').read_text(encoding='utf-8'))
features=np.load(run/'features.npz')['mean_normalised_ESM'];scores=np.load(run/'predictions.npz')['seed_scores']
assert len(sequences)==1415 and features.shape==(1415,1,480) and scores.shape==(3,1415)
assert set(sequences)=={r['sequence']for r in request['records']}
torch.set_num_threads(4);largest=0.
for seed in range(3):
    model=InteractionHead(material_dim=16)
    model.load_state_dict(load_file(model_dir/f'n100000_seed{seed}.safetensors'));model.task_trained=True
    replay=np.concatenate([model.predict(torch.tensor(features[i:i+128]),torch.full((len(features[i:i+128]),),2,dtype=torch.long)).numpy() for i in range(0,len(features),128)])
    largest=max(largest,float(np.max(np.abs(replay-scores[seed]))))
assert largest<1e-6
index={seq:i for i,seq in enumerate(sequences)};means=scores.mean(0)
for role,count in [('main',1130),('group_member',296)]:
    raw=[r for r in request['records']if r['role']==role]
    expected=sorted(raw,key=lambda r:(float(means[index[r['sequence']]]),r['id']))
    assert len(expected)==count
    assert [r['id']for r in expected]==[r['id']for r in ranking['groups'][role]]
    for position,(a,b)in enumerate(zip(expected,ranking['groups'][role]),1):
        assert a['sequence']==b['sequence'] and b['rank']==position and abs(b['score']-float(means[index[a['sequence']]]))<1e-10
manifest=json.loads((model_dir/'manifest.json').read_text())
checkpoint=ROOT/'cache/huggingface/hub/models--facebook--esm2_t12_35M_UR50D/snapshots'/manifest['revision']
tokenizer=AutoTokenizer.from_pretrained(checkpoint,local_files_only=True)
encoder=AutoModel.from_pretrained(checkpoint,local_files_only=True,add_pooling_layer=False).eval().requires_grad_(False)
selected=[index[ranking['C0HKC5']['sequence']],index[ranking['main_top30'][0]['sequence']],0,next(i for i,s in enumerate(sequences)if len(s)>1022)]
scale=np.load(model_dir/'normalisation.npz');errors=[]
for i in selected:
    seq=sequences[i];tokens=tokenizer([seq],return_tensors='pt',return_special_tokens_mask=True,truncation=False)
    special=tokens.pop('special_tokens_mask').bool()
    with torch.inference_mode():h=encoder(**tokens).last_hidden_state[0][~special[0]&tokens['attention_mask'][0].bool()].numpy()
    assert len(h)==len(seq)
    err=float(np.max(np.abs(((h-scale['feature_mean'])/scale['feature_std']).mean(0)-features[i,0])))
    assert err<1e-4;errors.append(err)
assert hashlib.sha256(Path(request['source']).read_bytes()).hexdigest()==request['source_sha256']
for filename,sha in manifest['copied_files'].items():assert hashlib.sha256((model_dir/filename).read_bytes()).hexdigest()==sha
result=dict(status='PASS',records=1426,unique_sequences=1415,source_and_frozen_models_unchanged=True,
    heads_replayed=3,max_prediction_error=largest,reencoded_sequences=4,max_encoding_error=max(errors),
    both_rankings_recomputed=True,C0_rank=ranking['C0HKC5']['rank'])
with(run/'verification.json').open('x',encoding='utf-8')as f:json.dump(result,f,indent=2)
print(json.dumps(result))
