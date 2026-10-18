"""Package existing evidence only; never train, score, or select a model."""
import csv
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/paper_freeze/exploration_v1'


def read(p): return json.loads((ROOT / p).read_text(encoding='utf-8'))


def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()


def write(name, text): (OUT / name).write_text(text, encoding='utf-8')


def table(name, rows):
    with (OUT / name).open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def main():
    assert not OUT.exists(), 'Never overwrite a paper freeze'
    OUT.mkdir(parents=True)
    refdir = 'outputs/pepbd_reference_expansion/run01/'
    compdir = 'outputs/pepbd_composition_control/run01/'
    p1dir = 'outputs/pepbd_p1_lstm/run01/'
    modeldir = 'outputs/esm_material_frozen/main_v1/'
    model = read(modeldir+'manifest.json')
    for name, h in model['copied_files'].items(): assert digest(ROOT/modeldir/name) == h
    inputs, scores = read(refdir+'inputs.json'), read(refdir+'scores.json')['references']
    comp, p1 = read(compdir+'results.json'), read(p1dir+'results.json')
    assert read(p1dir+'verification.json')['status'] == 'PASS'
    viewnames = ['whole_sequence_mean', 'mean_all_stride1_isolated12mer_scores', 'mean_noCP_isolated12mer_scores_diagnostic_only']
    ranks = {v:{key:i+1 for i,key in enumerate(sorted(scores, key=lambda k:(scores[k]['scores'][v]['mean'],k)))} for v in viewnames}
    assert [ranks[v]['C0HKC5_repository104'] for v in viewnames] == [4,4,11]
    rows = []
    for r in inputs['references']:
        row = dict(id=r['id'], length=r['length'], role=r['role'], sequence=r['sequence'])
        for v in viewnames:
            row[v] = scores[r['id']]['scores'][v]['mean']
            row[v+'_rank'] = ranks[v][r['id']]
        rows.append(row)
    table('candidate_pool_and_scores.csv', rows)
    write('candidate_pool.fasta', ''.join('>'+r['id']+'\n'+r['sequence']+'\n' for r in rows))
    table('composition_comparison.csv', [dict(cohort=c, model=m, Spearman=d['equal_material_Spearman'], PS_Spearman=d['per_material']['PS']['Spearman'], PS_top50_hits=d['per_material']['PS']['top50']['hits']) for c,v in comp['cohorts'].items() for m,d in v['metrics'].items()])
    table('P1_completed_before_stop.csv', [dict(model=m, Spearman=p1[m]['ensemble']['Spearman'], RMSE=p1[m]['ensemble']['RMSE'], R2=p1[m]['ensemble']['R2'], top50_hits=p1[m]['ensemble']['top50']['hits']) for m in ('LSTM','ESM')])
    table('external_direction_checks.csv', [dict(source='Assarsson2016 ITC', endpoint='fitted coverage', comparisons=3, whole_agree=0, all_windows_agree=3, caveat='same protein pair across 3 conditions'),dict(source='Assarsson2016 activity', endpoint='activity model derived coverage', comparisons=20, whole_agree=9, all_windows_agree=19, caveat='same family; dependent comparisons; secondary diagnostic'),dict(source='Brzozowska2009', endpoint='plateau mass per area', comparisons=6, whole_agree=1, all_windows_agree=3, caveat='protein-specific plateau doses; not fixed-dose affinity'),dict(source='Shikiya2013', endpoint='adsorbed fraction under matched baseline', comparisons=1, whole_agree=0, all_windows_agree=0, caveat='previously exposed lysozyme/BSA pair')])
    write('README.md', '''# 探索阶段论文冻结版 v1 · 2026-10-17

这一版固定已有证据，停止新增实验。模型用于提出值得测试的候选，不能输出已经验证的整蛋白吸附结论。

| 老师的要求 | 本阶段能回答的内容 | 不能扩大的说法 |
| --- | --- | --- |
| 使用AI | 冻结ESM编码器，实际训练材料交互预测网络，三个种子平均 | 客户端已接入该网络、已证明实际筛选效益 |
| 有别于传统先验特征的解释 | 在模拟任务上优于本次两个非线性组成对照，排序相关增益约0.031–0.035 | 已解释真实吸附机制、优于所有序列模型 |
| C0HKC5最好被推荐 | 固定14条参考序列中主评分第4；可列为靠前的探索性候选，另有用户报告的吸附实验支持 | AI独立发现C0、排名保证实际吸附、已经核实实验构建体 |

主模型固定为 ESM-MATERIAL-MAIN-100K-V1；整条序列评分为主视图。全12残基窗口平均为次要诊断，不含C/P窗口仅为覆盖受限诊断。不得看结果后挑选视图或缩小候选池。C0三个视图名次依次4/14、4/14、11/14；14条中含相关变体和诊断构建体，不等于14种独立蛋白。

P1在用户停止指令到达前已完成，不能写成“未做”。它作为已完成的补充比较保留：同一1万条PS训练、500验证、1000测试，三种子平均，LSTM排序相关0.7466，ESM为0.7149；ESM减LSTM为−0.0317，条件bootstrap区间[−0.0496,−0.0123]。这限制了“为什么必须用ESM”的论证：当前没有证据表明ESM在这一短肽任务上优于合理LSTM。此后不训练、不调参、不补模型。

阅读顺序：methods.md → results_and_limits.md。CSV给出完整对照、候选池和不理想结果；figures包含两幅可直接引用的图；manifest.json固定所有内容及其来源校验值。
''')
    write('methods.md', '''# 方法草稿

本研究探索序列与塑料材料的联合表示能否为候选优先级提供信息。训练目标为PepBD模拟评分，不是实验吸附量、结合概率或去除率。使用PE、PP、PS和PET四种材料的本地模拟记录，重复序列—材料记录以评分中位数汇总。主模型训练规模10万条，验证2000条，原测试4000条；材料顺序固定PE、PP、PS、PET。较低评分在同材料内较有利，不直接横向比较不同材料的绝对分值。

序列编码使用冻结的facebook/esm2_t12_35M_UR50D，版本6fbf070e65b0b7291e7bbcd451118c216cff79d8，对非特殊残基表示取均值。材料嵌入16维，序列投影及交互状态32维，通过材料条件变换和读出网络得到模拟评分。任务预测头18,145个可训练参数，编码器不更新；归一化文件和三个种子0、1、2的模型保持原样，三头预测等权平均。确切训练规则、验证选择及归一化来源以各原始protocol、config、history和manifest为准，避免用新归一化替换既有主模型。

组成对照使用18种氨基酸组成，设置相同预测主体与近似预测头参数量两个非线性对照，分别3,361与18,136个可训练参数；同时保留线性组成模型。各用同一10万训练和2000验证记录，全部种子训练完成后在两批各4000条的模拟记录上评估。主要指标为每种材料内Spearman排序相关再等权平均，另报PS前50名落入模拟评分最佳四分之一的数量。增益区间按当时采样组件成组bootstrap 1000次。

采样池实施相近序列组件隔离，并非全来源独立序列家族划分。后续全PS来源审计发现，允许不超过两个位置差异的连边可将全库串成一个组件。因此上述结果仅支持同模拟来源内的受控比较，不称为独立家族泛化或新盲测；两批测试共享训练来源，也不是两项独立研究。

参考案例固定14条序列及其构建映射，复用原5条评分并加入9条参考/变体/诊断条目；本次收尾不重新评分。PS整条序列主评分之外保留步长1的全部12残基窗口平均，以及不含C/P窗口诊断。完整序列、角色、分数及名次见candidate_pool_and_scores.csv；精确构建映射和来源见冻结的reference_inputs.json。C0为仓库104残基输入，与所核对UniProt条目一致，但条目本身标注片段；实际实验构建体尚未确认。模型不接收pH、盐、粒径、表面修饰及温度，不处理翻译后修饰与装配状态。

停止指令前完成的P1单列为补充对照，不替代主模型。它从既有PS训练记录按目标无关SHA256顺序固定抽取1万条，沿用500验证和1000测试；两臂目标标准化相同，ESM特征标准化仅由这1万训练估计。LSTM采用公开PS代码的18字母嵌入32维、三层64/32/32及线性输出，PyTorch实现46,689参数；ESM新预测头使用相同既有结构，只见相同1万PS标签。共同Adam 0.001、批量128、最多100轮、耐心15、验证MSE选权重、三个种子全部平均。这是基于作者结构的受控实现，并非原TensorFlow训练或论文数值的精确复现。原主模型不参与这次等数据量胜负判定。配对bootstrap 2000次；固定测试此前已被查看。
''')
    write('results_and_limits.md', '''# 结果与结论草稿

模型已在实际模拟记录上训练，深度学习确实参与了离线探索性评分。组成对照A/B中，ESM四材料等权Spearman为0.7648/0.7584；相同主体组成为0.7339/0.7253，参数量近似组成为0.7293/0.7261。四个增益区间均高于零，支持该表征在本次设置中提供超出这两种组成模型的信息。PS前50候选的模拟高分富集分别为ESM48/44、相同主体48/40、参数量近似47/41、线性46/43，随机期望12.5；并非每个预算都明显胜出，也不是实际吸附命中数。

“额外信息”尚不能唯一归因于残基顺序或某种物理作用。表征也可能包含局部组合及更复杂组成信息；同组成换序响应只说明计算模型对顺序敏感。疏水作用、静电、构象、表面可及性等可作为讨论假设，当前数据没有分离其贡献，不能写成已证实机制。新增LSTM结果进一步说明，序列信息的价值不等于预训练ESM的独占优势：相同小规模PS任务中LSTM表现更好，不能宣称选用ESM是因为其已战胜已有序列学习方法。ESM在本文中的定位是可复用预训练表示的一种探索方案。

在固定14条参考序列中，C0整条评分第4，全窗口均值第4，仅不含C/P窗口第11。主模型输入没有改变，C0评分也没有通过本轮重训提高。它可以作为靠前的探索性候选；用户报告其已有吸附实验支持，但这个已知正例不是AI独立发现，也不构成模型前瞻预测验证。C0只有22/93个窗口不含C/P，局部片段不能代表整条蛋白的全部信息；其长度及氨基酸支持域也与训练12肽不同。

外部不理想结果全部保留：Assarsson的ITC同蛋白对3条件，整条方向0/3、全窗口3/3；酶活推导覆盖量20个相关比较为9/20、19/20，不能写成95%真实吸附预测准确率。Brzozowska平台吸附量6比较为1/6、3/6；旧Shikiya溶菌酶/BSA对在主评分及窗口均值中均反向。Nasir定性筛查14条中7条有吸附支持、7条未知，未知不作阴性。不同终点不合并成总准确率。

BSA与溶菌酶在不同缓冲/pH背景中的平台吸附量顺序反转，而本模型在两种条件下给同一序列相同分数。这直接说明当前输入不足以描述条件依赖吸附。论文可以得出：深度序列表征在同源模拟任务上具有候选排序价值，并能提供固定参考池中的探索性优先级；从短肽模拟到实际整蛋白吸附的迁移仍未建立。不能得出：可靠整蛋白吸附预测、实验成功概率、优于LSTM、发现新吸附机制、证明跨材料共享必然优越或AI独立发现C0。

本阶段到此收束。缺失的构建体信息、条件泛化及前瞻实测证据作为局限和未来工作，不在本轮启动新实验。
''')
    sources = [refdir+x for x in ['inputs.json','scores.json','results.json','verification.json']] + [compdir+x for x in ['results.json','verification.json','config_snapshot.json','protocol_snapshot.md']] + [p1dir+x for x in ['manifest.json','results.json','verification.json','fit_complete.json']] + [modeldir+'manifest.json','outputs/pepbd_ps_connectivity/run01/verification.json','outputs/pepbd_protein_external_direction/run01/results.json']
    for src, dest in [(refdir+'inputs.json','reference_inputs.json'),(refdir+'scores.json','reference_scores.json'),(refdir+'results.json','reference_results.json'),(compdir+'results.json','composition_results.json'),(p1dir+'results.json','P1_results.json')]: shutil.copy2(ROOT/src,OUT/dest)
    model_copy = OUT/'model'; model_copy.mkdir()
    for name in [*model['copied_files'],'manifest.json']: shutil.copy2(ROOT/modeldir/name,model_copy/name)
    write('provenance_note.md', 'P1原协议将3d6bf0d386ecf3a5f05324138bfb8d31ae16b49c写成commit；已存GitHub API文件实际标识其为tree SHA。本文只称来源树快照；不改动已冻结训练协议，且此文字更正不影响模型或数值。\n')
    write('source_hashes.json',json.dumps({p:digest(ROOT/p) for p in sources},indent=2,ensure_ascii=False))
    print('Paper package written; no training or inference.',flush=True)


if __name__ == '__main__': main()
