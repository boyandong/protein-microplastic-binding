"""One fixed-model retrospective inference on the user's repository candidate."""
from pathlib import Path
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'tools'))
from pepbd_delta_prepare import digest, freeze


def main():
    import numpy as np
    import torch
    from transformers import AutoModel,AutoTokenizer
    from safetensors.torch import load_file
    from psbinder.product.pepbd_delta_model import InteractionHead
    run=ROOT/'outputs/pepbd_c0_inference/run01'
    if run.exists():raise ValueError('Inference already recorded; do not rescore to select a model')
    source=ROOT/'inputs/query_001.fasta'
    seq=''.join(line.strip() for line in source.read_text().splitlines() if not line.startswith('>'))
    assert len(seq)==104 and set(seq)<=set('ACDEFGHIKLMNPQRSTVWY')
    capacity=ROOT/'outputs/pepbd_material_capacity/run01'
    selected=json.loads((capacity/'results.json').read_text())
    assert selected['selected_dimension']==16
    prior=json.loads((ROOT/'outputs/pepbd_literature_challenge/run01/panel.json').read_text())
    model_path=ROOT/'src/psbinder/product/pepbd_delta_model.py'
    assert digest(model_path)==prior['model_sha256']
    assert digest(capacity/'normalisation.npz')==prior['normalisation_sha256']
    hashes={}
    for seed in (0,1,2):
        name=f'dim16_seed{seed}.safetensors'
        hashes[name]=digest(capacity/name)
        assert hashes[name]==prior['checkpoint_sha256'][name]
    revision='6fbf070e65b0b7291e7bbcd451118c216cff79d8'
    encpath=ROOT/'cache/huggingface/hub/models--facebook--esm2_t12_35M_UR50D/snapshots'/revision
    encoder_sha=digest(encpath/'model.safetensors')
    original_enc=json.loads((ROOT/'outputs/pepbd_delta_pilot/run01/encoding_manifest.json').read_text())
    assert encoder_sha==original_enc['weights_sha256']
    run.mkdir(parents=True)
    freeze(run/'request.json',dict(protocol_id='PEPBD-C0-INFERENCE-01',
        authorisation='User explicitly requested C0HKC5 prediction after fixed-model literature check',
        input_file=str(source.relative_to(ROOT)),input_sha256=digest(source),sequence=seq,length=len(seq),
        identity='repository104aa_candidate_assumed_C0HKC5_not_reconfirmed_experimental_construct',
        known_positive='user_reported_adsorption_on_1um_PS_retrospective_not_blind',
        architecture='ESM_mean_absolute_material16',seeds=[0,1,2],ensemble='mean_all_three',
        checkpoint_sha256=hashes,normalisation_sha256=prior['normalisation_sha256'],model_sha256=digest(model_path),
        encoder_revision=revision,encoder_weights_sha256=encoder_sha,runner_sha256=digest(Path(__file__)),
        no_training=True,no_threshold=True,no_window_selection=True,
        size_condition='1um_not_a_model_input',surface_condition='unmodified_not_a_model_input',
        domain_flags=['104aa_vs_12aa_training','contains_C_and_P_absent_in_task_training'],
        C_count=seq.count('C'),P_count=seq.count('P'),pretraining_novelty='not_audited'))
    (run/'runner_snapshot.py').write_bytes(Path(__file__).read_bytes())
    torch.set_num_threads(4)
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    tokenizer=AutoTokenizer.from_pretrained(encpath,local_files_only=True)
    encoder,loading=AutoModel.from_pretrained(encpath,local_files_only=True,add_pooling_layer=False,output_loading_info=True)
    assert not loading.get('missing_keys') and not loading.get('mismatched_keys')
    encoder.eval().requires_grad_(False)
    tokens=tokenizer([seq],return_tensors='pt',return_special_tokens_mask=True)
    special=tokens.pop('special_tokens_mask').bool()
    with torch.inference_mode():
        hidden=encoder(**tokens).last_hidden_state
    raw=hidden[0][~special[0]&tokens['attention_mask'][0].bool()].numpy()
    assert raw.shape==(104,480)
    scale=np.load(capacity/'normalisation.npz')
    normal=(raw-scale['feature_mean'])/scale['feature_std']
    X=torch.tensor(normal.mean(0)[None,None,:])
    np.savez_compressed(run/'features.npz',residue_ESM=raw,mean_normalised_ESM=X.numpy())
    output=[]
    for seed in (0,1,2):
        model=InteractionHead(material_dim=16)
        model.load_state_dict(load_file(capacity/f'dim16_seed{seed}.safetensors'))
        model.task_trained=True
        output.append([float(model.predict(X,torch.tensor([m]))[0]) for m in range(4)])
    prediction=np.asarray(output)
    assert prediction.shape==(3,4) and np.isfinite(prediction).all()
    # Reconstruct all three heads independently and replay from the saved feature file.
    replay=[]
    saved=torch.tensor(np.load(run/'features.npz')['mean_normalised_ESM'])
    for seed in (0,1,2):
        model=InteractionHead(material_dim=16)
        model.load_state_dict(load_file(capacity/f'dim16_seed{seed}.safetensors'));model.task_trained=True
        replay.append([float(model.predict(saved,torch.tensor([m]))[0]) for m in range(4)])
    error=float(np.max(np.abs(np.asarray(replay)-prediction)))
    assert error<1e-6
    result=dict(protocol_id='PEPBD-C0-INFERENCE-01',length=len(seq),
        scores={name:dict(standardised_simulation_proxy_mean=float(prediction[:,m].mean()),
            seed_scores=prediction[:,m].tolist(),seed_min=float(prediction[:,m].min()),seed_max=float(prediction[:,m].max()))
            for m,name in enumerate(['PE','PP','PS','PET'])},
        score_direction='lower_is_more_favourable_only_within_same_material',
        cross_material_ranking_valid=False,adsorption_probability=None,
        predicted_adsorption_status='not_calibrated_out_of_domain',size_specific_prediction=False,
        no_training=True,request_sha256=digest(run/'request.json'),features_sha256=digest(run/'features.npz'))
    freeze(run/'results.json',result)
    freeze(run/'verification.json',dict(status='PASS',checkpoints_replayed=3,
        max_prediction_error=error,encoder_shape=[104,480],results_sha256=digest(run/'results.json')))
    print(json.dumps(result,ensure_ascii=True,indent=2),flush=True)


if __name__=='__main__':main()
