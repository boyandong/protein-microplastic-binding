# 第一轮 PS 实验候选卡片

> 这是未校准的候选排序，不是结合概率；Removal 一律为 Unknown。

## demo_aromatic_positive — Aromatic positive demonstration protein

- 实验角色：High-priority candidate
- PS Binding 排名：**High**（全组 #1，机制分数 72.4/100）
- Removal：**Unknown**
- 置信度：**Medium**
- 首选热点：aa 5–13 `FYRWFLKKA`
- 主要依据：局部芳香族残基富集；热点具有局部正电特征；热点呈两亲性倾向
- 风险/限制：未用本项目真实实验校准；分数仅用于候选排序；Binding 排名不能解释为 Removal 潜力；序列较短，无法完成全部窗口尺度扫描

## demo_short — Short peptide demonstration

- 实验角色：High-priority candidate
- PS Binding 排名：**High**（全组 #2，机制分数 71.6/100）
- Removal：**Unknown**
- 置信度：**Low**
- 首选热点：aa 1–6 `WFYRKL`
- 主要依据：局部芳香族残基富集；热点具有局部正电特征；热点呈两亲性倾向
- 风险/限制：未用本项目真实实验校准；分数仅用于候选排序；Binding 排名不能解释为 Removal 潜力；序列较短，无法完成全部窗口尺度扫描

## demo_long — Long mixed demonstration

- 实验角色：Middle-range comparator
- PS Binding 排名：**Medium**（全组 #4，机制分数 50.7/100）
- Removal：**Unknown**
- 置信度：**Medium**
- 首选热点：aa 10–18 `ITFVGGNWK`
- 主要依据：局部芳香族残基富集
- 风险/限制：未用本项目真实实验校准；分数仅用于候选排序；Binding 排名不能解释为 Removal 潜力

## demo_hydrophobic — Hydrophobic demonstration protein

- 实验角色：Middle-range comparator
- PS Binding 排名：**Medium**（全组 #6，机制分数 41.9/100）
- Removal：**Unknown**
- 置信度：**Low**
- 首选热点：aa 6–14 `MFWVAILMF`
- 主要依据：局部芳香族残基富集；存在局部疏水斑块
- 风险/限制：未用本项目真实实验校准；分数仅用于候选排序；Binding 排名不能解释为 Removal 潜力；含疑似跨膜疏水片段，可能难以表达并造成假阳性；存在自身聚集/低溶解性风险；序列较短，无法完成全部窗口尺度扫描

## demo_neutral — Neutral comparison

- 实验角色：Length-matched low-rank control
- PS Binding 排名：**Low**（全组 #8，机制分数 18.3/100）
- Removal：**Unknown**
- 置信度：**Medium**
- 首选热点：aa 1–9 `MAGSTNQAP`
- 主要依据：由多个中等强度机制特征共同驱动
- 风险/限制：未用本项目真实实验校准；分数仅用于候选排序；Binding 排名不能解释为 Removal 潜力；序列较短，无法完成全部窗口尺度扫描

## demo_acidic — Acidic comparison protein

- 实验角色：Length-matched low-rank control
- PS Binding 排名：**Low**（全组 #9，机制分数 16.7/100）
- Removal：**Unknown**
- 置信度：**Medium**
- 首选热点：aa 5–13 `EDEDEGSSN`
- 主要依据：由多个中等强度机制特征共同驱动
- 风险/限制：未用本项目真实实验校准；分数仅用于候选排序；Binding 排名不能解释为 Removal 潜力；序列较短，无法完成全部窗口尺度扫描

## demo_cysteine_rich — Cysteine rich demonstration

- 实验角色：Additional comparator
- PS Binding 排名：**Medium**（全组 #3，机制分数 61.8/100）
- Removal：**Unknown**
- 置信度：**Medium**
- 首选热点：aa 17–25 `TNCCRKWFY`
- 主要依据：局部芳香族残基富集；热点具有局部正电特征；热点呈两亲性倾向；半胱氨酸富集，可能影响结构稳定性
- 风险/限制：未用本项目真实实验校准；分数仅用于候选排序；Binding 排名不能解释为 Removal 潜力；序列较短，无法完成全部窗口尺度扫描

## demo_mixed — Mixed demonstration protein

- 实验角色：Additional comparator
- PS Binding 排名：**Medium**（全组 #5，机制分数 43.1/100）
- Removal：**Unknown**
- 置信度：**Medium**
- 首选热点：aa 9–17 `VCGQDSVYF`
- 主要依据：局部芳香族残基富集
- 风险/限制：未用本项目真实实验校准；分数仅用于候选排序；Binding 排名不能解释为 Removal 潜力；序列较短，无法完成全部窗口尺度扫描
