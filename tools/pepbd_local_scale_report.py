"""Render the verified learning curve; no fitting or model selection."""
from pathlib import Path
import json
import csv
import sys

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'outputs/pepbd_local_scale/run01'

def main():
    result=json.loads((RUN/'results.json').read_text())
    verification=json.loads((RUN/'verification.json').read_text());assert verification['status']=='PASS'
    prepared=json.loads((RUN/'prepared.json').read_text())
    data=json.loads((RUN/'inputs.json').read_text())
    enc=json.loads((RUN/'encoding_manifest.json').read_text())
    fitted=json.loads((RUN/'fits_complete.json').read_text())
    sizes=sorted(map(int,result['rungs']))
    records=[]
    for n in sizes:
        for model in ('ESM','composition_ridge','material_only'):
            r=result['rungs'][str(n)][model]
            for material,p in r['per_material'].items():
                records.append(dict(train_records=n,model=model,material=material,Spearman=p['Spearman'],
                    MAE=p['MAE'],Huber=p['Huber'],top10_hits=p['top10']['hits'],top50_hits=p['top50']['hits'],
                    top10_random_hits=p['top10']['random_expected_hits'],top50_random_hits=p['top50']['random_expected_hits']))
    with (RUN/'learning_curve_metrics.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    lines=['# 固定网络的本地扩样结果 — 2026-10-17','',
        '用户选择本地执行后，已完成固定模型、三个训练规模的学习曲线。四张原始评分表合计',
        '**43,680,488 字节（约 44 MB）**，已在本地；这不包含模型权重、编码缓存和运行环境。',
        '本轮使用现有 CPU 环境，无服务器、上传、删除或依赖安装。','',
        '## 试验回答什么','',
        '回答“当前固定网络增加训练样本后，能否更好排序同来源模拟分数”。真实颗粒推荐收益仍需',
        '独立实测，不要求模型保证吸附成功，也不把代理任务改善包装成真实效用已证实。','',
        '模型始终为冻结 ESM35M 均值表示＋16维材料向量的绝对分数头，18,145 个可训练参数，',
        '种子0/1/2全部平均。只改变训练数据量；没有额外模块、架构/种子/阈值搜索。',
        '固定引用旧训练集拟合的特征/目标缩放，不使用新留出集拟合缩放或改变旧 checkpoint。','',
        '## 新划分和隔离','',
        '完整遍历四表并按材料/序列聚合分数中位数，从每材料唯一序列中按固定 SHA256 取40,000条，',
        '不按分数或表格前缀选样。合并样本与旧试验/已曝光的12肽建立 Hamming<=2 连通分量；',
        f'共排除 {data["exposed_component_records_excluded"]} 条处于曝光分量中的候选。训练总量为',
        f'{"、".join(format(n,",") for n in sizes)}，四材料均衡，较小训练组是较大组的子集。',
        f'所有规模共用 {result["val_rows"]:,} 条新验证记录和 {result["test_rows"]:,} 条新测试记录。',
        '验证只用于选训练轮数；所有预定模型完成后才计算测试结果。旧测试、C0和旧文献案例未重评分。',
        '全局保证本轮保留样本之间直接两残基内近邻不跨集合；不宣称经未抽中序列连接的全库家族、',
        '远同源或模拟轨迹独立。分数是记录的模拟代理，不是实测吸附标签。','',
        '## 四材料等权的新测试结果','',
        'Spearman 越大，说明模型对模拟目标的顺序判断越好；MAE 越小越好。Top50 命中指每材料',
        '优先选50条时，有多少落入该材料测试目标的最低四分位，不是实际吸附成功数。','',
        '| 总训练记录 | ESM 排序相关 | 组成 ridge 排序相关 | ESM MAE | ESM Top50 命中 | ridge Top50 命中 | 随机 Top50 期望 |',
        '|---:|---:|---:|---:|---:|---:|---:|']
    for n in sizes:
        r=result['rungs'][str(n)];a=r['ESM'];b=r['composition_ridge']
        random=sum(v['top50']['random_expected_hits'] for v in a['per_material'].values())/4
        lines.append(f'| {n:,} | {a["equal_material_Spearman"]:.4f} | {b["equal_material_Spearman"]:.4f} | {a["equal_material_MAE"]:.4f} | {a["equal_material_top50_hits"]:.2f} | {b["equal_material_top50_hits"]:.2f} | {random:.2f} |')
    lines+=['','## PS 单独看','','| 四材料总训练记录 | 其中 PS 训练记录 | ESM 排序相关 | ridge 排序相关 | ESM Top50 命中 | ridge Top50 命中 | 随机期望 |',
        '|---:|---:|---:|---:|---:|---:|---:|']
    for n in sizes:
        r=result['rungs'][str(n)];a=r['ESM']['per_material']['PS'];b=r['composition_ridge']['per_material']['PS']
        lines.append(f'| {n:,} | {n//4:,} | {a["Spearman"]:.4f} | {b["Spearman"]:.4f} | {a["top50"]["hits"]:.2f} | {b["top50"]["hits"]:.2f} | {a["top50"]["random_expected_hits"]:.2f} |')
    first=result['rungs'][str(sizes[0])]['ESM'];last=result['rungs'][str(sizes[-1])]['ESM']
    delta=last['equal_material_Spearman']-first['equal_material_Spearman']
    lines+=['','## 判读与边界','',
        f'从 {sizes[0]:,} 到 {sizes[-1]:,} 条训练记录，ESM 四材料等权排序相关变化为 {delta:+.4f}。',
        '这是本次固定设置下的描述性学习曲线，不是“大数据必然解决吸附”的结论。全部规模和所有',
        '材料结果均保留，不根据测试结果挑规模或反向调整网络；同一来源模拟数据不能算独立研究。',
        '各材料目标分别缩放，只比较同材料内的候选序列，不能将四种材料分数直接用于跨材料吸附排序。',
        '组成 ridge 在每规模各材料的训练子集拟合，原始频率＋固定 alpha=1，无逐维标准差放大。',
        '因此它是有效的简单排序参照；仍不能由它单独判断 ESM 是否学到了真实吸附机制。',
        '材料均值控制在同材料内全并列，Top50 期望即随机；其 Spearman 未定义而非0。',
        '原数据仍是无 C/P 的12肽，长蛋白、未修饰1umPS、标记/融合构建和溶液条件覆盖缺口不变。',
        '现阶段模型定位是探索性的潜力推荐依据，低排名不构成淘汰依据。后续应保留高/低排名',
        '对照和随机探索位，冻结候选后用小型实测面板检查推荐价值。','',
        '## 本地资源与复核','',
        f'数据准备 {prepared["elapsed_seconds"]:.1f} 秒；{enc["rows"]:,} 条唯一序列均值特征编码',
        f'{enc["elapsed_seconds"]:.1f} 秒；所有任务头和 ridge 拟合共 {fitted["elapsed_seconds"]:.1f} 秒。',
        f'均值缓存 {(RUN/"mean_ESM.npy").stat().st_size/1e6:.2f} MB；这是新缓存，不是原始44MB的一部分。',
        '这些为各阶段实测时间，不是未来机器性能保证。','',
        '8项相关软件测试通过。独立重新遍历原表重建哈希样本和重复中位数；另一种三段鸽巢检查',
        '验证近邻隔离；训练子集嵌套/均衡、测试标签改为NaN不影响拟合输入均通过。',
        f'四条逐条 ESM 重编码最大误差 {verification["encoder_singleton_max_error"]:.3g}；',
        f'所有任务头重放最大误差 {verification["checkpoint_test_max_error"]:.3g}；',
        f'ridge 独立正规方程最大误差 {verification["independent_ridge_max_error"]:.3g}。',
        f'{verification["protected_existing_artifacts"]} 个既有产物和 {verification["historical_files"]} 个历史文件哈希未变，含用户原有 B3 状态。','',
        '产物在 `outputs/pepbd_local_scale/run01/`：冻结协议/数据索引、源哈希、均值编码、全部模型、',
        '训练历程、测试预测、逐材料CSV、验证记录和学习曲线图。原试验保持冻结；无商业授权或',
        '实测吸附验证通过的额外推断。','']
    (ROOT/'docs/product/PEPBD_LOCAL_SCALE_RESULTS.md').write_text('\n'.join(lines),encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','DejaVu Sans'],'axes.unicode_minus':False})
    fig,axes=plt.subplots(1,3,figsize=(13,3.9),layout='constrained')
    for model,color,label in [('ESM','#1267a6','固定 ESM 网络'),('composition_ridge','#c47d22','组成 ridge')]:
        whole=[result['rungs'][str(n)][model]['equal_material_Spearman'] for n in sizes]
        ps=[result['rungs'][str(n)][model]['per_material']['PS']['Spearman'] for n in sizes]
        hits=[result['rungs'][str(n)][model]['equal_material_top50_hits'] for n in sizes]
        for ax,y in zip(axes,[whole,ps,hits]):ax.plot(sizes,y,'o-',color=color,label=label,linewidth=2)
    random=[sum(v['top50']['random_expected_hits'] for v in result['rungs'][str(n)]['ESM']['per_material'].values())/4 for n in sizes]
    axes[2].plot(sizes,random,'--',color='#777777',label='随机期望')
    for ax,title,ylabel in zip(axes,['四材料平均排序','PS 排序','模拟目标前四分位：Top50'],['Spearman','Spearman','命中数 / 50']):
        ax.set_xscale('log');ax.set_xticks(sizes,[f'{n:,}' for n in sizes]);ax.set_xlabel('总训练记录数')
        ax.set_title(title);ax.set_ylabel(ylabel);ax.grid(alpha=.2);ax.spines[['top','right']].set_visible(False)
    axes[0].legend(fontsize=9,loc='best');axes[2].legend(fontsize=9,loc='best')
    fig.suptitle('同一固定网络的本地扩样检查 · 模拟任务，不是真实吸附成功率',fontsize=12)
    fig.savefig(RUN/'learning_curve.png',dpi=170);plt.close(fig)
    print('Verified results document, CSV and learning curve saved')

if __name__=='__main__':main()
