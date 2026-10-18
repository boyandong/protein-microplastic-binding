from pathlib import Path
import json,sys,hashlib
import numpy as np
import torch
from safetensors.torch import load_file
from transformers import AutoTokenizer,AutoModel

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'src'))
from psbinder.product.pepbd_delta_model import InteractionHead
run=Path(__file__).parent;model_dir=ROOT/'outputs/esm_material_frozen/main_v1'
request=json.loads((run/'inputs.json').read_text(encoding='utf-8'))
ranking=json.loads((run/'rankings.json').read_text(encoding='utf-8'))
features=np.load(run/'features.npz')['mean_normalised_ESM']
scores=np.load(run/'predictions.npz')['seed_scores']
torch.set_num_threads(4)
largest=0.
for seed in range(3):
    model=InteractionHead(material_dim=16)
    model.load_state_dict(load_file(model_dir/f'n100000_seed{seed}.safetensors'));model.task_trained=True
    replay=np.concatenate([model.predict(torch.tensor(features[i:i+256]),torch.full((len(features[i:i+256]),),2,dtype=torch.long)).numpy() for i in range(0,len(features),256)])
    largest=max(largest,float(np.max(np.abs(replay-scores[seed]))))
assert largest<1e-6
order=sorted(range(3416),key=lambda i:(float(scores.mean(0)[i]),request['records'][i]['id']))
assert [request['records'][i]['id']for i in order]==[r['id']for r in ranking['all_rankings']]
manifest=json.loads((model_dir/'manifest.json').read_text())
checkpoint=ROOT/'cache/huggingface/hub/models--facebook--esm2_t12_35M_UR50D/snapshots'/manifest['revision']
tokenizer=AutoTokenizer.from_pretrained(checkpoint,local_files_only=True)
encoder=AutoModel.from_pretrained(checkpoint,local_files_only=True,add_pooling_layer=False).eval().requires_grad_(False)
selected=[order[0],order[29],min(range(3416),key=lambda i:request['records'][i]['length']),max(range(3416),key=lambda i:request['records'][i]['length'])]
scaler=np.load(model_dir/'normalisation.npz');errors=[]
for i in selected:
    q=request['records'][i];tokens=tokenizer([q['sequence']],return_tensors='pt',return_special_tokens_mask=True)
    special=tokens.pop('special_tokens_mask').bool()
    with torch.inference_mode():h=encoder(**tokens).last_hidden_state[0][~special[0]&tokens['attention_mask'][0].bool()].numpy()
    assert len(h)==q['length']
    error=float(np.max(np.abs(((h-scaler['feature_mean'])/scaler['feature_std']).mean(0)-features[i,0])))
    assert error<1e-4;errors.append(error)
assert hashlib.sha256(Path(request['source']).read_bytes()).hexdigest()==request['source_sha256']
result=dict(status='PASS',records=3416,heads_replayed=3,max_prediction_error=largest,
    independently_reencoded=4,max_encoding_error=max(errors),full_ranking_recomputed=True,
    source_unchanged=True,original_workbook_mapping_and_export_verified_separately=True)
with (run/'verification.json').open('x',encoding='utf-8')as f:json.dump(result,f,indent=2)
print(json.dumps(result))
