"""User-authorised original-length protein ranking with the fixed ESM100k model."""
from pathlib import Path
import argparse,json,sys,time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
from astral_dia_ps_rank import digest,write
RUN=ROOT/'outputs/astral_dia_protein_ps_ranking/20261017_run01'
MODEL=ROOT/'outputs/esm_material_frozen/main_v1'
SOURCE=Path('C:/Users/董伯言/Desktop/moringa-astralDIA-Result/outputs/01a04795-3a37-77d1-9177-255cddcb5716/AstralDIA_protein_IDs_and_UniProt_sequences.xlsx')


def prepare():
    import openpyxl
    if RUN.exists():raise ValueError('Existing run cannot be overwritten')
    wb=openpyxl.load_workbook(SOURCE,read_only=True,data_only=True)
    rows=[]
    for sheet,role in [('蛋白ID与序列','main'),('同组其他成员序列','group_member')]:
        for rownum,r in enumerate(wb[sheet].iter_rows(min_row=6,values_only=True),6):
            if not r or not r[0]:continue
            seq=str(r[17]).strip().upper() if len(r)>17 and r[17] else None
            assert seq and set(seq)<=set('ACDEFGHIKLMNPQRSTVWY')
            assert len(seq)==int(r[5])
            rows.append(dict(id=str(r[0]),sequence=seq,length=len(seq),role=role,source_sheet=sheet,source_row=rownum,
                current_uniprot_id=str(r[9] or ''),fragment=str(r[6] or ''),name=str(r[1] or ''),representative_id=str(r[8] or ''),
                original_report_length=r[4]))
    assert sum(r['role']=='main' for r in rows)==1130 and sum(r['role']=='group_member'for r in rows)==296
    assert all(len({r['id']for r in rows if r['role']==role})==sum(r['role']==role for r in rows) for role in ['main','group_member'])
    c0=next(r for r in rows if r['id']=='C0HKC5' and r['role']=='main')
    query=''.join(line.strip()for line in (ROOT/'inputs/query_001.fasta').read_text().splitlines()if not line.startswith('>'))
    assert c0['length']==104 and c0['sequence']==query
    manifest=json.loads((MODEL/'manifest.json').read_text())
    for file,sha in manifest['copied_files'].items():assert digest(MODEL/file)==sha
    RUN.mkdir(parents=True)
    write(RUN/'inputs.json',dict(source=str(SOURCE),source_sha256=digest(SOURCE),records=rows,
        model_id=manifest['model_id'],model_manifest_sha256=digest(MODEL/'manifest.json'),
        material='PS',material_index=2,seeds=[0,1,2],ensemble='mean_all3',no_training=True,
        sequence_policy='exact_database_sequence_from_columnR_no_signal_cleavage_or_truncation',
        long_sequence_policy='original_length_single_context_even_above1022;flag_context_extrapolation',
        ranking='separate_main_and_group_member_ascending_mean_then_ID_exact_ties',
        C0_sequence_matches_repository=True,unique_sequences=len({r['sequence']for r in rows}),
        counts={'main':1130,'group_member':296,'total':len(rows)},
        target='standardised_simulation_proxy_not_affinity_or_adsorption_probability'))
    print(json.dumps(dict(counts={'main':1130,'group_member':296},unique_sequences=len({r['sequence']for r in rows}),max_length=max(r['length']for r in rows))))


def score():
    import numpy as np
    import torch
    from transformers import AutoModel,AutoTokenizer
    from safetensors.torch import load_file
    sys.path.insert(0,str(ROOT/'src'))
    from psbinder.product.pepbd_delta_model import InteractionHead
    if (RUN/'inference_started.json').exists():raise ValueError('Already started; no blind retry')
    data=json.loads((RUN/'inputs.json').read_text(encoding='utf-8'))
    assert digest(SOURCE)==data['source_sha256']
    manifest=json.loads((MODEL/'manifest.json').read_text())
    assert digest(MODEL/'manifest.json')==data['model_manifest_sha256']
    for file,sha in manifest['copied_files'].items():assert digest(MODEL/file)==sha
    for file,sha in manifest['encoder_files'].items():assert digest(ROOT/file)==sha
    assert digest(ROOT/'src/psbinder/product/pepbd_delta_model.py')==manifest['copied_files']['model_source_snapshot.py']
    write(RUN/'inference_started.json',dict(inputs_sha256=digest(RUN/'inputs.json'),runner_sha256=digest(Path(__file__)),
        torch=torch.__version__,device='cpu',no_training=True))
    (RUN/'runner_snapshot.py').write_bytes(Path(__file__).read_bytes())
    torch.set_num_threads(4);torch.manual_seed(0);torch.use_deterministic_algorithms(True)
    path=ROOT/'cache/huggingface/hub/models--facebook--esm2_t12_35M_UR50D/snapshots'/manifest['revision']
    tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True)
    encoder,loading=AutoModel.from_pretrained(path,local_files_only=True,add_pooling_layer=False,output_loading_info=True)
    assert not loading.get('missing_keys') and not loading.get('mismatched_keys')
    encoder.eval().requires_grad_(False)
    print('Attention implementation: '+str(encoder.config._attn_implementation),flush=True)
    scaler=np.load(MODEL/'normalisation.npz');rows=data['records']
    sequences=sorted({r['sequence']for r in rows},key=lambda seq:(len(seq),seq))
    features=np.empty((len(sequences),1,480),dtype=np.float32)
    start=0;last=time.monotonic()
    with torch.inference_mode():
        while start<len(sequences):
            count=1
            while count<8 and start+count<len(sequences):
                length=len(sequences[start+count])
                if (count+1)*length>3072 or (count+1)*length*length>1800000:break
                count+=1
            batch=sequences[start:start+count]
            tokens=tokenizer(batch,padding=True,return_tensors='pt',return_special_tokens_mask=True,truncation=False)
            special=tokens.pop('special_tokens_mask').bool()
            hidden=encoder(**tokens).last_hidden_state.numpy()
            for j,seq in enumerate(batch):
                residue=hidden[j][~special[j].numpy()&tokens['attention_mask'][j].numpy().astype(bool)]
                assert residue.shape==(len(seq),480)
                features[start+j,0]=((residue-scaler['feature_mean'])/scaler['feature_std']).mean(0)
            start+=len(batch)
            if time.monotonic()-last>15 or start==len(sequences):
                print(f'Encoded {start}/{len(sequences)} unique proteins; latest length={len(batch[-1])}',flush=True);last=time.monotonic()
    assert np.isfinite(features).all()
    np.savez_compressed(RUN/'features.npz',mean_normalised_ESM=features)
    write(RUN/'sequence_index.json',sequences)
    scores=[]
    for seed in range(3):
        model=InteractionHead(material_dim=16)
        model.load_state_dict(load_file(MODEL/f'n100000_seed{seed}.safetensors'));model.task_trained=True
        scores.append(np.concatenate([model.predict(torch.tensor(features[i:i+128]),torch.full((len(features[i:i+128]),),2,dtype=torch.long)).numpy() for i in range(0,len(features),128)]))
    scores=np.stack(scores);mean=scores.mean(0);index={seq:i for i,seq in enumerate(sequences)}
    np.savez_compressed(RUN/'predictions.npz',seed_scores=scores)
    groups={}
    for role in ('main','group_member'):
        enriched=[dict(**r,score=float(mean[index[r['sequence']]]),seed_scores=scores[:,index[r['sequence']]].tolist(),
                       context_over1022=r['length']>1022)for r in rows if r['role']==role]
        enriched.sort(key=lambda r:(r['score'],r['id']))
        groups[role]=[dict(rank=i,**r)for i,r in enumerate(enriched,1)]
    c0=next(r for r in groups['main']if r['id']=='C0HKC5')
    write(RUN/'rankings.json',dict(material='PS',groups=groups,main_top30=groups['main'][:30],C0HKC5=c0,
        context_over1022_count=sum(r['length']>1022 for r in rows),
        model_id=manifest['model_id'],inputs_sha256=digest(RUN/'inputs.json'),
        features_sha256=digest(RUN/'features.npz'),predictions_sha256=digest(RUN/'predictions.npz')))
    assert digest(SOURCE)==data['source_sha256']
    print(json.dumps(dict(status='SCORED',total=1426,unique=len(sequences),C0_rank=c0['rank'],C0_score=c0['score']),ensure_ascii=True),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('stage',choices=['prepare','score']);args=parser.parse_args()
    {'prepare':prepare,'score':score}[args.stage]()
