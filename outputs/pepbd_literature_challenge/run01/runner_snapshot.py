"""Frozen retrospective literature check, not adsorption calibration or training."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'tools'))
from pepbd_delta_prepare import digest, freeze

SOURCES = ROOT / 'data/customer_sources/literature_challenge_20261016'
RUN = ROOT / 'outputs/pepbd_literature_challenge/run01'
CAPACITY = ROOT / 'outputs/pepbd_material_capacity/run01'
OLD = ROOT / 'outputs/pepbd_delta_pilot/run01'
PROTOCOL = ROOT / 'docs/product/PEPBD_LITERATURE_CHALLENGE_PROTOCOL.md'


def prepare():
    if RUN.exists():
        raise ValueError('Challenge already prepared; do not revise after predictions')
    wt = ''.join((SOURCES / 'P82243.fasta').read_text().splitlines()[1:])
    assert wt == 'AIKLVQSPNGNFAASFVLDGTKWIFKSKYYDSSKGYWVGIYEVWDRK'
    ta2 = 'YSRCQLQGFNCVVRSYGLPTIPCCRGLTCRSYFPGSTYGRCQRY'
    assert ''.join((SOURCES / 'Q9U8X3.fasta').read_text().splitlines()[1:]).endswith(ta2)
    def mutate(*changes):
        out = list(wt)
        for position, original, replacement in changes:
            assert out[position - 1] == original
            out[position - 1] = replacement
        return ''.join(out)
    candidates = []
    def add(name, sequence, materials, source, context, match):
        candidates.append(dict(id=name, sequence=sequence, materials=materials, source=source,
                               experimental_context=context, construct_match=match))
    add('LCI_WT', wt, ['PP', 'PS'], ['PMC10212970', 'PMC6415234', 'PMC12529122'],
        'EGFP fusion on PP fibers/PS particles; fusion binding on PP plates and PS SPR chips', 'anchor_domain_only_fusion_not_reconstructed')
    for name, seq in [('LCI_Y29R', mutate((29, 'Y', 'R'))), ('LCI_G35R', mutate((35, 'G', 'R'))),
                      ('LCI_KR2', mutate((29, 'Y', 'R'), (35, 'G', 'R')))]:
        add(name, seq, ['PP'], ['PMC6415234'], 'EGFP fusion PP binding after 1mM Triton X-100 selection',
            'anchor_domain_only_fusion_not_reconstructed')
    add('LCI_L4H', mutate((4, 'L', 'H')), ['PS'], ['PMC12529122'],
        'EGFP fusion PS plates and PS-coated SPR chips; improved retention/surface coverage',
        'anchor_domain_only_fusion_not_reconstructed')
    add('TA2_mature', ta2, ['PS'], ['PMC10212970'], 'EGFP fusion PS particles; AuNP-conjugated anchor assay',
        'mature_anchor_only_fusion_and_conjugation_omitted')
    add('PSBP_HWGMWSY', 'HWGMWSY', ['PS'], ['PMC8982333'], 'FITC-Ahx-labelled peptide on ground PS and recovered PS particles',
        'peptide_core_only_FITC_Ahx_omitted')
    add('PPBP_MPAVMSSAQVPR', 'MPAVMSSAQVPR', ['PP'], ['PMC8982333'], 'FITC-Ahx-labelled peptide on ground PP; DI water and 3.5% NaCl',
        'peptide_core_only_FITC_Ahx_omitted')
    add('PEBP_LPPWKHKTSGVA', 'LPPWKHKTSGVA', ['PP'], ['PMC8982333'],
        'Despite its name, measured PP binding; lower than PPBP in 3.5% NaCl, similar in DI water; no PE-positive claim',
        'peptide_core_only_FITC_Ahx_omitted')
    add('PB_TUP', 'VHWDFRQWWQPS', ['PS'], ['PMC5453990'], 'phage display and fusion peptide on PS plates, pH-dependent',
        'displayed_motif_only_phage_and_fusion_omitted')
    add('PS19', 'RAFIASRRIKRP', ['PS'], ['https://pmc.ncbi.nlm.nih.gov/articles/PMC4047793/'],
        'DNA-CGG-PS19 tether on 1.025um sulfate-bearing PS beads; not pristine PS', 'core_only_CGG_DNA_omitted')
    add('PS19_6', 'RIIIRRIRR', ['PS', 'PP'], ['PMC12558382'],
        '5-FAM chemical peptide binding on plates; manuscript also describes three tandem copies for constructs; exact chemical construct unresolved',
        'core_motif_only_tandem_and_label_ambiguity_not_quantitative_KD_input')
    add('PS23', 'AGLRLKKAAIHR', ['PS', 'PP'], ['PMC12558382'],
        '5-FAM chemical peptide binding on plates; manuscript also describes three tandem copies for constructs; exact chemical construct unresolved',
        'core_motif_only_tandem_and_label_ambiguity_not_quantitative_KD_input')
    comparisons = [dict(id='PP_saline_PPBP_over_PEBP', stronger='PPBP_MPAVMSSAQVPR', weaker='PEBP_LPPWKHKTSGVA',
        material='PP', source='PMC8982333', endpoint='FITC-labelled PP binding efficiency at 3.5% NaCl; not DI water tie'),
        *[dict(id=name+'_over_WT_PP', stronger=name, weaker='LCI_WT', material='PP', source='PMC6415234',
               endpoint='fusion retention under 1mM Triton X-100, not equilibrium_KD_order')
          for name in ('LCI_Y29R', 'LCI_G35R', 'LCI_KR2')],
        dict(id='L4H_over_WT_PS', stronger='LCI_L4H', weaker='LCI_WT', material='PS', source='PMC12529122',
             endpoint='fusion PS retention/surface coverage, not affinity_constant')]
    import numpy as np
    rng = np.random.default_rng(20261016)
    query = []
    for c in candidates:
        query.append(dict(id=c['id'], sequence=c['sequence'], role='literature_core', parent=c['id']))
        seen = {c['sequence']}
        for i in range(10):
            while True:
                seq = ''.join(rng.permutation(list(c['sequence'])))
                if seq not in seen:
                    break
            seen.add(seq)
            query.append(dict(id=f'{c["id"]}_shuffle{i}', sequence=seq,
                              role='unlabelled_composition_matched_control', parent=c['id']))
    capacity = json.loads((CAPACITY / 'results.json').read_text())
    assert capacity['selected_dimension'] == 16
    checkpoints = {f'dim16_seed{s}.safetensors': capacity['checkpoint_sha256'][f'dim16_seed{s}.safetensors'] for s in (0, 1, 2)}
    old = json.loads((OLD / 'inputs.json').read_text())
    overlap = {}
    for c in candidates:
        neighbours = [r for r in old['records'] if len(r['sequence']) == len(c['sequence'])]
        distance = min((sum(a != b for a, b in zip(c['sequence'], r['sequence'])) for r in neighbours), default=None)
        overlap[c['id']] = dict(min_Hamming_to_any_pilot_record=distance,
            exact_task_head_training_overlap=any(c['sequence'] == r['sequence'] and r['split'] == 'train' for r in neighbours),
            domain_flags=([f'length_{len(c["sequence"])}_versus_training12'] if len(c['sequence']) != 12 else []) +
                         (['contains_C_or_P_absent_from_training'] if set(c['sequence']) & set('CP') else []),
            pretraining_novelty='not_audited')
    RUN.mkdir(parents=True)
    freeze(RUN / 'panel.json', dict(protocol_id='PEPBD-LITERATURE-CHECK-01', candidates=candidates,
        comparisons=comparisons, queries=query, overlap=overlap, selected_dimension=16,
        checkpoint_sha256=checkpoints, normalisation_sha256=digest(CAPACITY / 'normalisation.npz'),
        source_sha256={p.name:digest(p) for p in sorted(SOURCES.iterdir()) if p.is_file()},
        source_urls={p.stem:f'https://www.ebi.ac.uk/europepmc/webservices/rest/{p.stem}/fullTextXML'
                     for p in SOURCES.glob('PMC*.xml')},
        protocol_sha256=digest(PROTOCOL), runner_sha256=digest(Path(__file__)),
        model_sha256=digest(ROOT / 'src/psbinder/product/pepbd_delta_model.py'),
        shuffle_seed=20261016, all_candidates_published_known_positives=True,
        real_sequence_negative_controls=0, no_retraining=True, retrospective_not_blind=True,
        unavailable='RSC supplementary PDF403/404 and EuropePMC supplementary archive timeout; TA2-M1/M2 and exact quantitative four-peptide ranking excluded'))
    (RUN / 'runner_snapshot.py').write_bytes(Path(__file__).read_bytes())
    (RUN / 'protocol_snapshot.md').write_bytes(PROTOCOL.read_bytes())
    print(json.dumps(dict(candidates=len(candidates), queries=len(query), comparisons=len(comparisons), status='PANEL_FROZEN_BEFORE_INFERENCE')))


def run():
    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer
    from safetensors.torch import load_file
    from psbinder.product.pepbd_delta_model import InteractionHead
    if (RUN / 'inference_started.json').exists():
        raise ValueError('Inference already started; no automatic reruns or changed panel')
    panel = json.loads((RUN / 'panel.json').read_text())
    assert digest(Path(__file__)) == panel['runner_sha256']
    assert digest(PROTOCOL) == panel['protocol_sha256']
    assert digest(ROOT / 'src/psbinder/product/pepbd_delta_model.py') == panel['model_sha256']
    assert digest(CAPACITY / 'normalisation.npz') == panel['normalisation_sha256']
    for name, sha in panel['checkpoint_sha256'].items():
        assert digest(CAPACITY / name) == sha
    for name, sha in panel['source_sha256'].items():
        assert digest(SOURCES / name) == sha
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(0)
    revision = '6fbf070e65b0b7291e7bbcd451118c216cff79d8'
    path = ROOT / 'cache/huggingface/hub/models--facebook--esm2_t12_35M_UR50D/snapshots' / revision
    enc = json.loads((OLD / 'encoding_manifest.json').read_text())
    assert digest(path / 'model.safetensors') == enc['weights_sha256']
    freeze(RUN / 'inference_started.json', dict(panel_sha256=digest(RUN / 'panel.json'),
        encoder_weights_sha256=enc['weights_sha256'], encoder_revision=revision, torch=torch.__version__, no_training=True))
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    esm, loading = AutoModel.from_pretrained(path, local_files_only=True, add_pooling_layer=False, output_loading_info=True)
    assert not loading.get('missing_keys') and not loading.get('mismatched_keys')
    esm.eval().requires_grad_(False)
    scaler = np.load(CAPACITY / 'normalisation.npz')
    features = []
    with torch.inference_mode():
        for start in range(0, len(panel['queries']), 16):
            batch = panel['queries'][start:start+16]
            tokens = tokenizer([q['sequence'] for q in batch], padding=True, return_special_tokens_mask=True, return_tensors='pt')
            special = tokens.pop('special_tokens_mask').bool()
            hidden = esm(**tokens).last_hidden_state
            for i, q in enumerate(batch):
                residue = hidden[i][~special[i] & tokens['attention_mask'][i].bool()].numpy()
                assert residue.shape == (len(q['sequence']), 480)
                features.append(((residue - scaler['feature_mean']) / scaler['feature_std']).mean(0))
            print(f'Encoded {min(start+16,len(panel["queries"]))}/{len(panel["queries"])}', flush=True)
    X = np.asarray(features, dtype=np.float32)[:, None, :]
    np.savez_compressed(RUN / 'features.npz', mean_normalised_ESM=X)
    output = []
    for seed in (0, 1, 2):
        model = InteractionHead(material_dim=16)
        model.load_state_dict(load_file(CAPACITY / f'dim16_seed{seed}.safetensors'))
        model.task_trained = True
        output.append(np.stack([model.predict(torch.tensor(X), torch.full((len(X),), m, dtype=torch.long)).numpy()
                                for m in range(4)], axis=1))
    scores = np.stack(output)
    assert scores.shape == (3, len(X), 4) and np.isfinite(scores).all()
    np.savez_compressed(RUN / 'predictions.npz', standardised_proxy_scores=scores)
    mean = scores.mean(0)
    materials = ['PE', 'PP', 'PS', 'PET']
    ids = {q['id']:i for i, q in enumerate(panel['queries'])}
    diagnostics = []
    for c in panel['candidates']:
        i = ids[c['id']]
        controls = [j for j, q in enumerate(panel['queries']) if q['parent'] == c['id'] and q['role'].startswith('unlabelled')]
        per = {}
        for material in c['materials']:
            m = materials.index(material)
            per[material] = dict(proxy_score=float(mean[i, m]), seed_scores=scores[:, i, m].tolist(),
                fraction_unlabelled_shuffles_scored_less_favourably=float(np.mean(mean[i,m] < mean[controls,m])))
        diagnostics.append(dict(id=c['id'], length=len(c['sequence']), materials=per, domain=panel['overlap'][c['id']],
                                construct_match=c['construct_match']))
    comparisons = []
    for c in panel['comparisons']:
        a,b,m = ids[c['stronger']], ids[c['weaker']], materials.index(c['material'])
        delta = scores[:,a,m] - scores[:,b,m]
        comparisons.append({**c, 'predicted_stronger_minus_weaker':float(delta.mean()),
                            'seed_differences':delta.tolist(), 'direction_agrees':bool(delta.mean() < 0),
                            'each_seed_agrees':(delta < 0).tolist(),
                            'conditions_and_construct_matched':False})
    result = dict(protocol_id=panel['protocol_id'], diagnostics=diagnostics, comparisons=comparisons,
        descriptive_direction_agreements=sum(c['direction_agrees'] for c in comparisons),
        descriptive_comparisons=len(comparisons), independent_matched_construct_validation=False,
        calibrated_adsorption_probability=False, known_positive_recall='not_defined_no_threshold_or_real_negative_panel',
        no_training=True, C0HKC5_scored=False,
        panel_sha256=digest(RUN / 'panel.json'), predictions_sha256=digest(RUN / 'predictions.npz'))
    freeze(RUN / 'results.json', result)
    print(json.dumps(result, ensure_ascii=True, indent=2), flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['prepare','run'])
    args=parser.parse_args()
    {'prepare':prepare, 'run':run}[args.stage]()
