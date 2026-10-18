"""Explicitly authorised all-peptide inference using the fixed100k main model."""
from pathlib import Path
import argparse
import hashlib
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'outputs/astral_dia_ps_ranking/20261017_run01'
SOURCE=Path('C:/Users/董伯言/Desktop/moringa-astralDIA-Result/outputs/01a04795-3a37-77d1-9177-255cddcb5716/AstralDIA_all_detected_peptides.xlsx')
MODEL=ROOT/'outputs/esm_material_frozen/main_v1'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path,data):
    with path.open('x',encoding='utf-8') as stream:json.dump(data,stream,ensure_ascii=False,indent=2,allow_nan=False)


def prepare():
    import openpyxl
    if RUN.exists():raise ValueError('Run already exists')
    wb=openpyxl.load_workbook(SOURCE,read_only=True,data_only=True)
    records=[]
    for rownum,row in enumerate(wb['去重序列清单'].iter_rows(min_row=5,values_only=True),5):
        if len(row)<2 or not row[1]:continue
        seq=str(row[1]).strip().upper()
        assert set(seq)<=set('ACDEFGHIKLMNPQRSTVWY')
        assert len(seq)==int(row[2])
        records.append(dict(id=str(row[0]),sequence=seq,length=len(seq),protein_id=str(row[3] or ''),source_row=rownum))
    assert len(records)==3416 and len({r['id']for r in records})==len(records)==len({r['sequence']for r in records})
    detailed=[r for r in wb['全部肽段明细'].iter_rows(min_row=5,values_only=True) if len(r)>2 and r[2]]
    assert len(detailed)==4029
    assert {r[2]for r in detailed}=={r['sequence']for r in records}
    mapping={r['sequence']:r['id']for r in records}
    assert all(mapping[r[2]]==r[1] for r in detailed)
    manifest=json.loads((MODEL/'manifest.json').read_text())
    for name,sha in manifest['copied_files'].items():assert digest(MODEL/name)==sha
    RUN.mkdir(parents=True)
    write(RUN/'inputs.json',dict(source=str(SOURCE),source_sha256=digest(SOURCE),source_sheet='去重序列清单',
        original_detection_records=len(detailed),unique_peptides=len(records),records=records,
        model_id=manifest['model_id'],model_manifest_sha256=digest(MODEL/'manifest.json'),
        material='PS',material_index=2,material_assumption='previous_project_target_PS',
        seeds=[0,1,2],pooling='whole_sequence_residue_mean_no_truncation',
        ranking='ascending_three_seed_mean_then_original_PEP_ID_for_exact_ties',
        target='standardised_simulation_proxy_not_adsorption_probability',
        modification_policy='unmodified_core_sequence_column_only; original modifications not encoded',
        no_training=True,requested_top_k=30))
    print(json.dumps(dict(unique_peptides=len(records),detection_records=len(detailed),min_length=min(r['length']for r in records),max_length=max(r['length']for r in records))))


def score():
    import numpy as np
    import torch
    from transformers import AutoModel,AutoTokenizer
    from safetensors.torch import load_file
    sys.path.insert(0,str(ROOT/'src'))
    from psbinder.product.pepbd_delta_model import InteractionHead
    if (RUN/'inference_started.json').exists():raise ValueError('Inference already started; do not overwrite')
    data=json.loads((RUN/'inputs.json').read_text(encoding='utf-8'))
    assert digest(SOURCE)==data['source_sha256']
    manifest=json.loads((MODEL/'manifest.json').read_text())
    assert digest(MODEL/'manifest.json')==data['model_manifest_sha256']
    for name,sha in manifest['copied_files'].items():assert digest(MODEL/name)==sha
    for name,sha in manifest['encoder_files'].items():assert digest(ROOT/name)==sha
    assert digest(ROOT/'src/psbinder/product/pepbd_delta_model.py')==manifest['copied_files']['model_source_snapshot.py']
    write(RUN/'inference_started.json',dict(inputs_sha256=digest(RUN/'inputs.json'),runner_sha256=digest(Path(__file__)),
        torch=torch.__version__,device='cpu',no_training=True,model_manifest_sha256=data['model_manifest_sha256']))
    (RUN/'runner_snapshot.py').write_bytes(Path(__file__).read_bytes())
    torch.set_num_threads(4);torch.manual_seed(0);torch.use_deterministic_algorithms(True)
    checkpoint=ROOT/'cache/huggingface/hub/models--facebook--esm2_t12_35M_UR50D/snapshots'/manifest['revision']
    tokenizer=AutoTokenizer.from_pretrained(checkpoint,local_files_only=True)
    encoder,loading=AutoModel.from_pretrained(checkpoint,local_files_only=True,add_pooling_layer=False,output_loading_info=True)
    assert not loading.get('missing_keys') and not loading.get('mismatched_keys')
    encoder.eval().requires_grad_(False)
    scale=np.load(MODEL/'normalisation.npz')
    records=data['records'];features=np.empty((len(records),1,480),dtype=np.float32)
    # Sort by length for efficient padding, then restore source order exactly.
    order=sorted(range(len(records)),key=lambda i:(records[i]['length'],records[i]['id']))
    with torch.inference_mode():
        for start in range(0,len(order),64):
            ii=order[start:start+64]
            tokens=tokenizer([records[i]['sequence']for i in ii],padding=True,return_tensors='pt',return_special_tokens_mask=True)
            special=tokens.pop('special_tokens_mask').bool()
            hidden=encoder(**tokens).last_hidden_state.numpy()
            for j,i in enumerate(ii):
                residue=hidden[j][~special[j].numpy() & tokens['attention_mask'][j].numpy().astype(bool)]
                assert len(residue)==records[i]['length']
                features[i,0]=((residue-scale['feature_mean'])/scale['feature_std']).mean(0)
            if start%512==0:print(f'Encoded {min(start+64,len(order))}/{len(order)}',flush=True)
    np.savez_compressed(RUN/'features.npz',mean_normalised_ESM=features)
    predictions=[]
    for seed in (0,1,2):
        model=InteractionHead(material_dim=16)
        model.load_state_dict(load_file(MODEL/f'n100000_seed{seed}.safetensors'));model.task_trained=True
        pred=np.concatenate([model.predict(torch.tensor(features[i:i+256]),torch.full((len(features[i:i+256]),),2,dtype=torch.long)).numpy()
                             for i in range(0,len(features),256)])
        predictions.append(pred)
    predictions=np.stack(predictions)
    assert predictions.shape==(3,3416) and np.isfinite(predictions).all()
    np.savez_compressed(RUN/'predictions.npz',seed_scores=predictions)
    average=predictions.mean(0)
    ranked=sorted(range(len(records)),key=lambda i:(float(average[i]),records[i]['id']))
    results=[dict(rank=rank,**records[i],score=float(average[i]),seed_scores=predictions[:,i].tolist()) for rank,i in enumerate(ranked,1)]
    write(RUN/'rankings.json',dict(material='PS',score_direction='lower_is_more_favourable',ranked_count=len(results),
        all_rankings=results,top30=results[:30],input_sha256=digest(RUN/'inputs.json'),features_sha256=digest(RUN/'features.npz'),
        predictions_sha256=digest(RUN/'predictions.npz'),contains_C_or_P=sum(bool(set(r['sequence'])&set('CP'))for r in records),
        length_not12=sum(r['length']!=12 for r in records)))
    print(json.dumps(dict(scored=len(results),top_id=results[0]['id'],top_score=results[0]['score']),ensure_ascii=True),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('stage',choices=['prepare','score']);args=parser.parse_args()
    {'prepare':prepare,'score':score}[args.stage]()
