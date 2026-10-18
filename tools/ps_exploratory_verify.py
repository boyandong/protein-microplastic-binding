"""Independent replay and safety-of-interpretation checks for the frozen shortlist."""
from pathlib import Path
from collections import Counter,defaultdict
import itertools
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'tools'),str(ROOT/'src')]
from pepbd_delta_prepare import digest,freeze

def main():
    import numpy as np
    import torch
    from transformers import AutoTokenizer,AutoModel
    from safetensors.torch import load_file
    from scipy.stats import rankdata
    from psbinder.product.pepbd_delta_model import InteractionHead
    from ps_exploratory_panel import checked,select,RUN,LEARN,priority
    from pepbd_local_scale import fractions
    m=checked();panel=json.loads((RUN/'selected_panel.json').read_text());rows=panel['candidates']
    pred=np.load(RUN/'predictions.npz');feat=np.load(RUN/'features.npz');ids=[r['id'] for r in m['queries']]
    assert digest(RUN/'predictions.npz')==panel['predictions_sha256']
    assert digest(RUN/'panel_manifest.json')==panel['manifest_sha256']
    lookup={r['id']:r for r in m['queries']};families=defaultdict(list)
    for r in m['queries']:
        assert len(r['sequence'])==12 and not(set(r['sequence'])&set('CP'))
        assert r['label']=='unmeasured_unknown'
        families[r['family']].append(r)
    assert len(families)==256
    for family in families.values():
        assert len(family)==4 and len({r['sequence'] for r in family})==4
        assert all(Counter(r['sequence'])==Counter(family[0]['sequence']) for r in family)
    refs=set(m['reference_sequences']);eligible=set(m['eligible_ids'])
    # A <=2 mismatch pair must share at least one of the three4mer blocks.
    checked_pairs=0
    for offset in (0,4,8):
        buckets=defaultdict(list)
        for s in refs:buckets[s[offset:offset+4]].append(s)
        for name in eligible:
            seq=lookup[name]['sequence']
            for ref in buckets[seq[offset:offset+4]]:
                checked_pairs+=1
                assert sum(a!=b for a,b in zip(seq,ref))>2
    random=[];seen=set()
    for name in sorted(eligible,key=lambda n:priority(n,m['protocol']['random_seed']+1)):
        f=lookup[name]['family']
        if f not in seen:seen.add(f);random.append(name)
        if len(random)==2:break
    assert random==m['preinference_random_ids']
    X=feat['normalised_mean'];torch.set_num_threads(4);max_error=0.;ridge_error=0.
    for n in [1000,10000,100000]:
        for i,seed in enumerate([0,1,2]):
            head=InteractionHead(material_dim=16);head.load_state_dict(load_file(LEARN/f'n{n}_seed{seed}.safetensors'));head.task_trained=True
            value=head.predict(torch.tensor(X),torch.full((len(X),),2,dtype=torch.long)).numpy()
            error=float(np.max(np.abs(value-pred[f'n{n}'][i])));assert error<1e-6;max_error=max(max_error,error)
        ridge=json.loads((LEARN/f'ridge_{n}.json').read_text())['PS']
        value=np.array([fractions(r['sequence']) for r in m['queries']])@np.array(ridge['coefficient'])+ridge['intercept']
        error=float(np.max(np.abs(value-pred[f'ridge_{n}'])));assert error<1e-10;ridge_error=max(ridge_error,error)
    selected=select(m,pred['n100000'].mean(0),pred['n100000'],pred['ridge_100000'])
    assert [(r['slot'],r['id']) for r in selected]==[(r['slot'],r['id']) for r in rows]
    assert len(rows)==8 and len({r['sequence'] for r in rows})==8
    assert [r['id'] for r in rows if r['slot'].startswith('R')]==random
    selected_by_slot={r['slot']:r for r in rows}
    priorities=[r for r in rows if r['slot'].startswith('A')]
    assert len(priorities)==3 and len({r['family'] for r in priorities})==3
    for a,b in itertools.combinations(priorities,2):assert sum(x!=y for x,y in zip(a['sequence'],b['sequence']))>=6
    pairs=[]
    for r in rows:
        assert r['measured_binding'] is None and r['label']=='unmeasured_unknown'
        if r['paired_to']:
            a=selected_by_slot[r['paired_to']];assert Counter(a['sequence'])==Counter(r['sequence'])
            assert abs(a['composition_ridge_proxy']-r['composition_ridge_proxy'])<1e-12
            ai,bi=ids.index(a['id']),ids.index(r['id'])
            differences=pred['n100000'][:,ai]-pred['n100000'][:,bi]
            pairs.append(dict(priority=a['slot'],control=r['slot'],ensemble_proxy_difference=float(differences.mean()),
                seed_differences=differences.tolist(),same_composition=True,measured_difference=None,
                smaller_rung_differences={str(n):float((pred[f'n{n}'][:,ai]-pred[f'n{n}'][:,bi]).mean()) for n in [1000,10000]}))
    reference=np.array([list(s.encode()) for s in sorted(refs)],dtype=np.uint8)
    min_distances={r['slot']:int(np.count_nonzero(reference!=np.array(list(r['sequence'].encode()),dtype=np.uint8),axis=1).min()) for r in rows}
    assert min(min_distances.values())>=3
    tokenizer=AutoTokenizer.from_pretrained(ROOT/m['encoder_path'],local_files_only=True)
    encoder=AutoModel.from_pretrained(ROOT/m['encoder_path'],local_files_only=True,add_pooling_layer=False)
    encoder.eval().requires_grad_(False);errors=[]
    for slot in ['A1','B1','R2','D1']:
        r=selected_by_slot[slot];i=ids.index(r['id']);token=tokenizer(r['sequence'],return_tensors='pt')
        with torch.inference_mode():encoded=encoder(**token).last_hidden_state[0,1:-1].numpy().mean(0)
        error=float(np.max(np.abs(encoded-feat['raw_mean'][i])));assert error<1e-4;errors.append(error)
    protected=json.loads((RUN/'protected_before.json').read_text());assert all(digest(ROOT/p)==h for p,h in protected.items())
    historical=json.loads((ROOT/'docs/product/research_snapshot.json').read_text())['files']
    assert all(digest(ROOT/p)==h for p,h in historical.items())
    local=json.loads((LEARN/'inputs.json').read_text())
    assert all(digest(ROOT/p)==v['sha256'] for p,v in local['sources'].items())
    freeze(RUN/'verification.json',dict(status='PASS',all9heads_replayed=True,checkpoint_max_error=max_error,
        ridge_max_error=ridge_error,independent_encoder_max_error=max(errors),selector_replayed=True,
        random_slots_fixed_before_inference=True,all_candidate_binding_labels_unknown=True,
        candidate_pool_no_reference_Hamming_le2=True,pigeonhole_distance_pairs_checked=checked_pairs,
        selected_nearest_reference_Hamming=min_distances,protected_artifacts=len(protected),historical_files=len(historical),
        old_raw_sources_unchanged=True,results_sha256=digest(RUN/'selected_panel.json'),
        predictions_sha256=digest(RUN/'predictions.npz'),verifier_sha256=digest(Path(__file__))))
    freeze(RUN/'paired_order_diagnostics.json',dict(pairs=pairs,post_selection_descriptive_only=True,
        independent_experimental_validation=False,no_model_selection=True))
    roles={'A1':'优先推荐1','A2':'优先推荐2','A3':'优先推荐3','B1':'A1同组成排列对照','B2':'A2同组成排列对照',
           'R1':'评分前随机抽定','R2':'评分前随机抽定','D1':'网络/组成规则分歧'}
    text=['# PS 探索候选卡 — 2026-10-17','',
        '状态：计算推荐，全部未测、未采购。范围：12肽；不能代表完整蛋白推荐。',
        '构建提案：标准L残基、游离N端/羧基C端、不加荧光或融合标签。尚未核实与模拟端基设置完全一致。','',
        '| 编号 | 序列 | 为什么留这个位置 |','|---|---|---|']
    for r in rows:text.append(f'| {r["slot"]} | {r["sequence"]} | {roles[r["slot"]]} |')
    text+=['','A1/A2/A3在三个模型中都靠前，但只是这个候选池内的相对排序，没有吸附概率。',
        'B1/B2与对应A肽组成完全相同，模型仍认为它们都较有潜力；对照不等于阴性。',
        'R1/R2在评分前抽定，随机位也可能是好候选；不得因分数高低替换。',
        'D1用于观察简单组成规则与网络的分歧，不是已知失败序列。',
        '同组成对之间，A1/B1的排列偏好在扩样后发生反转：它是值得测的假设，尚无实测支持。',
        '优先候选含较多W等芳香残基；可溶性、聚集、管壁损失与端基状态均未验证。',
        '实际同批1umPS的表面、缓冲、浓度、定量回收和端点须在实验前固定；未开展实验。',
        '本卡是小型探索面板。高低排名和同组成配对不是独立的已知强弱标签，也不用于声称筛选收益。','']
    (RUN/'candidate_cards.md').write_text('\n'.join(text),encoding='utf-8')
    print(json.dumps(dict(verified=True,heads_max_error=max_error,encoder_max_error=max(errors),nearest_reference=min_distances,pairs=pairs),indent=2))

if __name__=='__main__':main()
