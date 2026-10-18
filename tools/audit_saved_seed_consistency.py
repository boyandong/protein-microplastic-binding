"""Read-only audit of saved main-model predictions and historical losses."""
import hashlib
import json
from pathlib import Path
from itertools import combinations
import numpy as np
from scipy.stats import rankdata, spearmanr

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/seed_consistency_audit/20261017_run01'


def audit(scores, target=None):
    scores=np.asarray(scores)
    n=scores.shape[1];k=int(.3*n)
    ranks=np.stack([rankdata(s,method='ordinal') for s in scores])
    top=ranks<=k;bottom=ranks>n-k
    common_top=top.all(0);common_bottom=bottom.all(0)
    conflict=top.any(0)&bottom.any(0)
    result={'n':n,'tail_k':k,'common_top_count':int(common_top.sum()),'common_top_fraction_of_one_tail':float(common_top.sum()/k),'common_bottom_count':int(common_bottom.sum()),'any_top_bottom_conflict_count':int(conflict.sum()),'any_top_bottom_conflict_fraction_all':float(conflict.mean()),'pairwise':[]}
    for i,j in combinations(range(3),2):
        c=(top[i]&bottom[j])|(top[j]&bottom[i])
        result['pairwise'].append({'seeds':[i,j],'spearman':float(spearmanr(scores[i],scores[j]).statistic),'top_intersection':int((top[i]&top[j]).sum()),'top_jaccard':float((top[i]&top[j]).sum()/(top[i]|top[j]).sum()),'top_bottom_conflict_count':int(c.sum()),'conflict_fraction_all':float(c.mean()),'conflict_fraction_top_union':float(c.sum()/(top[i]|top[j]).sum())})
    if target is not None:
        target=np.asarray(target);true_percentile=(rankdata(target)-1)/(n-1)
        result['spearman_vs_PepBD']=[float(spearmanr(s,target).statistic) for s in scores]
        result['ensemble_spearman_vs_PepBD']=float(spearmanr(scores.mean(0),target).statistic)
        result['target_summary']={}
        for name,mask in [('common_top',common_top),('common_bottom',common_bottom),('conflict',conflict)]:
            result['target_summary'][name]={'n':int(mask.sum()),'standardised_target_q25_median_q75':np.quantile(target[mask],[.25,.5,.75]).tolist() if mask.any() else None,'true_rank_percentile_q25_median_q75':np.quantile(true_percentile[mask],[.25,.5,.75]).tolist() if mask.any() else None,'true_top30_count':int((mask&(true_percentile<.3)).sum()),'true_bottom30_count':int((mask&(true_percentile>=.7)).sum())}
        # Ground-truth separation between candidates whose relative ordering reverses
        # across two seeds' extreme sets. No arbitrary correctness threshold.
        result['opposite_extreme_pair_target_gaps']=[]
        for i,j in combinations(range(3),2):
            a=np.flatnonzero(top[i]&bottom[j]);b=np.flatnonzero(bottom[i]&top[j])
            if len(a) and len(b):
                gap=target[a,None]-target[b][None,:]
                result['opposite_extreme_pair_target_gaps'].append({'seeds':[i,j],'candidate_counts':[len(a),len(b)],'pair_count':int(gap.size),'abs_standardised_target_gap_q25_median_q75':np.quantile(np.abs(gap),[.25,.5,.75]).tolist(),'fraction_gap_exceeds_test_target_IQR':float((np.abs(gap)>np.subtract(*np.quantile(target,[.75,.25]))).mean()),'fraction_seed_i_direction_correct':float((gap<0).mean()),'ties':int((gap==0).sum())})
    return result,conflict,ranks


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    source=ROOT/'outputs/pepbd_local_scale/run01'
    data=np.load(source/'test_predictions.npz');scores=data['n100000'];target=data['target'];material=data['material']
    result={'model':'ESM-MATERIAL-MAIN-100K-V1','scope':'Post-hoc analysis of existing saved predictions only. PepBD labels are simulation targets, not wet adsorption measurements. Lower is favourable. Tails use floor(0.3*N); ties in original row order. No fitting, inference, tuning, or candidate changes. Conflicts are a candidate ranked top30 by at least one seed AND bottom30 by another. No pooled cross-material correlations.','source_prediction_sha256':hashlib.sha256((source/'test_predictions.npz').read_bytes()).hexdigest(),'PepBD':{},'AstralDIA':{},'losses':{}}
    raw_inputs=json.loads((source/'inputs.json').read_text(encoding='utf-8'))
    test_rows=[raw_inputs['records'][i] for i in raw_inputs['split_indices']['test']]
    conflicts=[]
    for m,name in enumerate(['PE','PP','PS','PET']):
        mask=material==m
        result['PepBD'][name],c,r=audit(scores[:,mask],target[mask])
        rows=[row for row,keep in zip(test_rows,mask) if keep]
        for idx in np.flatnonzero(c):
            conflicts.append({'material':name,'sequence':rows[idx]['sequence'],'raw_PepBD_target':rows[idx]['target'],'standardised_target':float(target[mask][idx]),'seed_scores':scores[:,mask][:,idx].tolist(),'seed_ranks':r[:,idx].tolist()})
    for seed in range(3):
        h=json.loads((source/f'n100000_seed{seed}_history.json').read_text())
        result['losses'][str(seed)]={'selected_epoch':h['selected_epoch'],'epochs_run':len(h['history']),'selected_validation_Huber':h['validation_Huber'],'first_validation_Huber':h['history'][0],'last_validation_Huber':h['history'][-1],'train_loss':'NOT_LOGGED: historical loop used training Huber but only saved validation histories. No retraining/reconstruction.', 'validation_history':h['history']}
    paths={'peptides':ROOT/'outputs/astral_dia_ps_ranking/20261017_run01/rankings.json','main_proteins':ROOT/'outputs/astral_dia_protein_ps_ranking/20261017_run01/rankings.json'}
    for label,path in paths.items():
        d=json.loads(path.read_text(encoding='utf-8'));rows=d['all_rankings'] if label=='peptides' else d['groups']['main']
        rows=sorted(rows,key=lambda r:r['id'])
        result['AstralDIA'][label],_,_=audit(np.array([r['seed_scores'] for r in rows]).T)
    (OUT/'audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    (OUT/'PepBD_conflict_candidates.json').write_text(json.dumps(conflicts,ensure_ascii=False,indent=2),encoding='utf-8')
    compact={k:v for k,v in result.items() if k!='losses'}
    compact['losses']={k:{a:b for a,b in v.items() if a!='validation_history'} for k,v in result['losses'].items()}
    print(json.dumps(compact,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
