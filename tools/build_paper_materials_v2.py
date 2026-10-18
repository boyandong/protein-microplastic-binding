"""Present frozen results as methods, readable tables and three substantive figures."""
import csv
import hashlib
import json
import shutil
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT/'outputs/paper_freeze/exploration_v1'
OUT = ROOT/'outputs/paper_freeze/exploration_v2'
FONT = FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
plt.rcParams.update({'font.family':FONT.get_name(),'font.size':10,'axes.unicode_minus':False,'svg.fonttype':'none'})


def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()


def mdtable(head, rows):
    return '| '+' | '.join(head)+' |\n| '+' | '.join(['---']*len(head))+' |\n'+''.join('| '+' | '.join(map(str,row))+' |\n' for row in rows)


def save(fig, name):
    for ext in ('png','svg'): fig.savefig(OUT/'figures'/f'{name}.{ext}',dpi=180,bbox_inches='tight',facecolor='white')
    plt.close(fig)


def main():
    assert not (OUT/'manifest.json').exists(), 'Already sealed'
    original = json.loads((OLD/'manifest.json').read_text(encoding='utf-8'))
    for p,h in original['files'].items(): assert sha(OLD/p)==h
    if not OUT.exists(): shutil.copytree(OLD,OUT,ignore=shutil.ignore_patterns('manifest.json','README.md'))
    shutil.copy2(OLD/'model/manifest.json',OUT/'model/manifest.json')
    (OUT/'figures').mkdir(exist_ok=True)
    comp=json.loads((OUT/'composition_results.json').read_text(encoding='utf-8'))
    refs=list(csv.DictReader((OUT/'candidate_pool_and_scores.csv').open(encoding='utf-8-sig')))
    refs.sort(key=lambda r:int(r['whole_sequence_mean_rank']))
    names={'C0HKC5_repository104':'C0HKC5（104 aa）','P02769':'BSA','P00698':'溶菌酶','P00711':'α-乳白蛋白','P61823':'RNase A','HSA':'HSA','OVA':'卵清蛋白','Calbindin_WT_reference':'Calbindin WT参考','betaLG_A_reference':'β-乳球蛋白 A参考','betaLG_B_reference':'β-乳球蛋白 B参考','HCAI':'HCA I','HCAII_WT_diagnostic':'HCA II WT诊断','HCAII_pseudoWT':'HCA II pseudo-WT','trHCAII_pseudoWT':'截短 HCA II pseudo-WT'}
    # Fig1: the actual frozen mean-pooling architecture, not hypothetical variants.
    fig,ax=plt.subplots(figsize=(13,6));ax.set(xlim=(0,13),ylim=(0,6));ax.axis('off')
    def box(x,y,w,h,text,fc):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.06,rounding_size=.12',facecolor=fc,edgecolor='#577483',linewidth=1.2))
        ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=11)
    def arrow(a,b): ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=15,color='#425b67',lw=1.4))
    box(.25,4,1.5,1,'氨基酸序列\n训练输入为12肽','#edf3f7')
    box(2.2,4,2.4,1,'冻结的 ESM-2\n逐残基编码','#d9eaf1')
    box(5.1,4,1.8,1,'残基均值池化\n480维 → 32维','#d9eaf1')
    box(.25,1.4,1.5,1,'材料类别\nPE / PP\nPS / PET','#fff1d8')
    box(2.2,1.4,2.4,1,'可训练材料嵌入\n16维','#f7e5c4')
    box(5.1,1.4,1.8,1,'材料条件映射\n生成 γ 和 β','#f7e5c4')
    box(7.5,3.1,2.0,1.1,'材料条件调制\n形成32维交互表示','#d9eee4')
    box(10,3.1,2.5,1.1,'交互表示＋材料嵌入\n读出网络 → 模拟评分','#d9eee4')
    for a,b in [((1.8,4.5),(2.15,4.5)),((4.65,4.5),(5.05,4.5)),((1.8,1.9),(2.15,1.9)),((4.65,1.9),(5.05,1.9)),((6.95,4.5),(7.5,3.9)),((6.95,1.9),(8.3,3.05)),((9.55,3.65),(9.95,3.65))]:arrow(a,b)
    ax.plot([3.4,3.4,11.2],[1.34,.95,.95],color='#425b67',lw=1.4)
    arrow((11.2,.95),(11.2,3.04))
    ax.text(8.5,2.55,'h = tanh[z ⊙ (1 + tanh γ) + β]',ha='center',fontsize=10,color='#35584a')
    ax.text(6.4,5.65,'图1  ESM—材料交互模型架构',ha='center',fontsize=17,weight='bold')
    ax.text(6.4,.55,'冻结序列编码器；训练任务预测头（18,145参数）；三个随机种子的预测取平均',ha='center',fontsize=11)
    ax.text(6.4,.15,'训练信号：PepBD模拟评分；在同一种材料内，分数越低越优先',ha='center',fontsize=10,color='#52636a')
    save(fig,'01_model_architecture')
    # Fig2: composition comparison and actionable screening budget in separate panels.
    fig,axes=plt.subplots(1,2,figsize=(12,5.5))
    models=[('ESM','ESM模型'),('composition_same_body','组成网络：相同主体'),('composition_capacity_control','组成网络：参数量近似'),('ridge','线性组成模型')]
    colors=['#197489','#d29b43','#8271a0','#87979d']
    x=np.arange(4);width=.33
    for j,c in enumerate(('A','B')):
        ys=[comp['cohorts'][c]['metrics'][m]['equal_material_Spearman'] for m,_ in models]
        axes[0].bar(x+(j-.5)*width,ys,width,label='测试批次 '+c,color='#197489' if j==0 else '#94c5cf')
        for xx,yy in zip(x+(j-.5)*width,ys): axes[0].text(xx,yy+.006,f'{yy:.3f}',ha='center',fontsize=8)
    axes[0].set(xticks=x,xticklabels=['ESM','组成\n相同主体','组成\n参数量近似','线性组成'],ylim=(0,.88),ylabel='四材料等权 Spearman',title='A  模拟任务排序表现');axes[0].legend(frameon=False,fontsize=9)
    for i,(m,label) in enumerate(models):
        vals=[comp['cohorts'][c]['metrics'][m]['per_material']['PS']['top50']['hits'] for c in ('A','B')]
        axes[1].bar(np.arange(2)+(i-1.5)*.18,vals,.18,label=label,color=colors[i])
        for xx,yy in zip(np.arange(2)+(i-1.5)*.18,vals):axes[1].text(xx,yy+.5,str(int(yy)),ha='center',fontsize=8)
    axes[1].axhline(12.5,color='#7e888c',ls='--',lw=1)
    axes[1].text(.5,13.5,'随机期望 12.5',ha='center',fontsize=9,color='#5d6d73')
    axes[1].set(xticks=[0,1],xticklabels=['测试批次 A','测试批次 B'],ylim=(0,57),ylabel='前50名中落入模拟最佳四分之一的数量',title='B  PS候选初筛表现')
    axes[1].legend(loc='upper center',bbox_to_anchor=(.5,-.15),ncol=2,fontsize=8,frameon=False)
    for a in axes:a.spines[['top','right']].set_visible(False);a.grid(axis='y',alpha=.15);a.set_axisbelow(True)
    fig.subplots_adjust(wspace=.32,bottom=.25,top=.84)
    fig.suptitle('图2  ESM与组成特征对照',fontsize=16,weight='bold')
    fig.text(.5,.025,'同一训练与验证记录；每批4,000条测试记录。这里的高分候选指模拟目标，不是实测吸附命中。',ha='center',fontsize=10)
    save(fig,'02_composition_comparison')
    # Fig3: complete primary-ranking case, no favorable-pool removal.
    fig,ax=plt.subplots(figsize=(10,7))
    ys=np.arange(14);vals=[float(r['whole_sequence_mean']) for r in refs]
    ax.barh(ys,vals,color=['#d49634' if r['id']=='C0HKC5_repository104' else '#79aebb' for r in refs],height=.65)
    ax.set(yticks=ys,yticklabels=[f"{i+1}. {names.get(r['id'],r['id'])}" for i,r in enumerate(refs)],xlabel='PS整条序列主评分（越低越优先）',title='图3  固定参考池中的探索性推荐排序')
    ax.invert_yaxis();ax.axvline(0,color='#8a969a',lw=.7)
    for i,v in enumerate(vals):ax.text(v+(.015 if v>=0 else -.015),i,f'{v:.3f}',ha='left' if v>=0 else 'right',va='center',fontsize=9)
    ax.set_xlim(min(vals)-.2,max(vals)+.2);ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True);ax.spines[['top','right']].set_visible(False)
    fig.subplots_adjust(left=.30,bottom=.15,top=.90)
    fig.text(.5,.045,'C0HKC5在14条参考序列中排第4。完整保留相关变体与诊断条目；名次表示探索性优先级。',ha='center',fontsize=10)
    save(fig,'03_C0_recommendation_case')
    # Human-readable, copyable tables: not merely a CSV directory.
    t1=mdtable(['模型','输入','任务头参数','整体ρ A','整体ρ B','PS前50命中 A/B'],[[label,'ESM表示＋材料' if m=='ESM' else '氨基酸组成＋材料',{'ESM':'18,145','composition_same_body':'3,361','composition_capacity_control':'18,136','ridge':'分材料线性系数'}[m],f"{comp['cohorts']['A']['metrics'][m]['equal_material_Spearman']:.4f}",f"{comp['cohorts']['B']['metrics'][m]['equal_material_Spearman']:.4f}",f"{int(comp['cohorts']['A']['metrics'][m]['per_material']['PS']['top50']['hits'])} / {int(comp['cohorts']['B']['metrics'][m]['per_material']['PS']['top50']['hits'])}"] for m,label in models])
    t2=mdtable(['批次','非线性组成对照','ESM排序增益','95%条件区间'],[[c,label,f"{comp['cohorts'][c]['ESM_minus_baseline_Spearman'][m]:.4f}",f"[{comp['cohorts'][c]['paired_component_bootstrap_95CI'][m]['lower']:.4f}, {comp['cohorts'][c]['paired_component_bootstrap_95CI'][m]['upper']:.4f}]"] for c in ('A','B') for m,label in models[1:3]])
    t3=mdtable(['主评分名次','参考序列','长度','主评分'],[[i+1,names.get(r['id'],r['id']),r['length'],f"{float(r['whole_sequence_mean']):.4f}"] for i,r in enumerate(refs)])
    methods='''研究使用PE、PP、PS和PET的PepBD模拟评分训练候选排序模型，重复序列—材料记录以中位数汇总。主模型使用10万条训练记录、2000条验证记录，冻结ESM-2编码器，将残基表示取均值后投影到32维；16维材料表示生成条件参数，调制序列表示，再由读出网络预测模拟评分。三个种子0、1、2等权平均。训练采用AdamW、学习率0.001、权重衰减0.001、批量128，以标准化目标的Huber损失训练，最多100轮，耐心15；按验证集四材料等权Huber最小值选择权重。沿用原先训练拟合的固定归一化文件。具体优化器以原始训练实现为准。\n\n组成对照使用相同10万训练和2000验证记录，在两批各4000条测试记录上比较。两个非线性组成网络分别控制预测主体及预测头参数量；另列线性组成基线。整体指标是四材料内Spearman等权平均；候选筛选指标为PS前50名中落入模拟目标最佳四分之一的数量，随机期望12.5。按采样组件bootstrap 1000次计算条件区间。\n'''
    # Verify optimizer from source rather than assuming a library default.
    source=(ROOT/'tools/pepbd_local_scale.py').read_text(encoding='utf-8')
    assert 'AdamW' in source
    captions='''图1展示实际冻结主模型的两路输入、序列表征、材料条件交互与评分输出。冻结仅针对ESM编码器，任务预测头确实经过训练。图中不包含条件变量或未采用的额外模型模块。\n\n图2比较ESM与组成对照的模拟排序及候选初筛结果。A/B为同来源的两个测试批次，共享训练集；参数控制针对任务预测头，不包含预训练编码器总参数。\n\n图3展示完整14条清单的PS整条主评分排序。分值为固定模型的探索性输出，不是吸附量；参考清单含相关变体及诊断条目。C0排第4，全窗口平均同为第4，不含C/P窗口诊断为第11；该诊断仅覆盖其22/93个窗口。\n'''
    case='''C0HKC5采用既有104残基输入，主模型和分数均未为此案例修改。在完整14条参考清单中，C0主评分第4，可列入优先测试候选。用户已有吸附实验支持，使这一候选具有进一步研究价值；这是对已知候选的探索性排序，不是AI独立发现。实际实验构建体与参考输入的对应仍需确认。\n\n较合理的理解是：预训练表示可能提供了组成比例以外的局部组合与上下文信息；现有结果尚未分离这些贡献，也没有证明具体吸附机制。模型未输入pH、盐、粒径及表面修饰，真实条件变化可能改变排序。外部检查的有利和不理想结果一并保留在external_direction_checks.csv及results_and_limits.md中。\n'''
    doc='# 方法、对比表与推荐案例\n\n## 方法\n\n'+methods+'\n![模型架构](figures/01_model_architecture.png)\n\n## 表1：组成对照与候选初筛\n\n'+t1+'\n## 表2：相对非线性组成对照的增益\n\n'+t2+'\n![组成对照](figures/02_composition_comparison.png)\n\n## 推荐案例\n\n'+case+'\n![C0推荐案例](figures/03_C0_recommendation_case.png)\n\n## 表3：完整参考池主评分\n\n'+t3+'\n## 图注\n\n'+captions
    (OUT/'paper_materials.md').write_text(doc,encoding='utf-8')
    (OUT/'tables.md').write_text('# 表1：组成对照\n\n'+t1+'\n# 表2：排序增益\n\n'+t2+'\n# 表3：完整参考池\n\n'+t3,encoding='utf-8')
    (OUT/'README.md').write_text('# 论文整理材料 v2\n\n从paper_materials.md阅读方法、三张表、推荐案例和三幅图。tables.md可直接复制表格；figures提供PNG及可编辑SVG。固定模型、完整候选池和原始结果沿用v1，不增加实验或重新评分。\n',encoding='utf-8')
    print('Created v2: methods, 3 readable tables, C0 case, 3 PNG/SVG figures. Review before sealing.')


if __name__=='__main__':main()
