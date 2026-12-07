# `P v2` 升级方案（四层大白话版 & 云端前定稿）

> 作用范围：仅限 `amp_mvp/p_pretrain/` 与 `amp_mvp/ea_data/` 隔离试验区；不改动上层冻结目录的任何文件。
> 定稿日期：2026-12-04

---

## 1. 先立住已验证的基线结论（第 4 层已在本地盖棺定论）

在不改 `P v1` 任何参数的前提下，我们在本地跑完了第 4 层“交卷方式”对照实验（完整指标见 [ea_layer4_eval.json](file:///C:/Users/%E8%91%A3%E4%BC%AF%E8%A8%80/Desktop/AI%20moringa/amp_mvp/ea_data/results/ea_layer4_eval.json)），结论非常清楚：

1. **第 4 层最优架构已定型**：**1 楼确定性物理公式（`CorePhys86`）稳稳托底 + 2 楼“实验室条件去逐个对照氨基酸位置（`Cross-Attention`）”学增量**。
   - 同条件修饰对比（2,896 对）：从旧混拼法 **`60.74%`** 救回 **`70.65% ~ 71.50%`**，且把老办法 **`212` 次手性位置平局压到只剩 `2~3` 次**（其中 N 端修饰从 `51.56%` 涨到 **`67.19%`**，C 端+手性从 `82.48%` 涨到 **`86.86%`**）；
   - 少样本冷启动（250 / 600 条肽）：`R²` 与 `Spearman` 全指标超越老物理公式（`Sp 0.387 -> 0.395`、`0.409 -> 0.438`）；
   - 跨实验室迁移（`DBAASP -> APEXDB`）：全指标反超老物理公式（`AUROC 0.737 -> 0.747`，活跃肽 `Sp 0.514 -> 0.517`，`R² 0.140 -> 0.144`）。
2. **但也用对照组 `L4_ResPos_Only_CrossAttn` 实锤抓出了 `P v1` 底座的 3 个硬伤（单靠换接口救不回来）**：
   - **天然线性肽排不准强弱**：纯 `P v1` 在 `APEXDB` 上虽然“判有效/无效”拿到最高 `AUROC = 0.7611`，但活跃肽内部连续排序仅 `Sp = 0.3189 / R² = -0.0881`（老公式为 `0.5143 / +0.1401`）；
   - **C 端 / 环化 / 单手性直觉不够尖**：脱离老公式后，纯 `P v1` 分别掉到 `75.8% / 63.3% / 48.8%`；
   - **全量未冲破天花板**：Split-0 全量 `R²` 停在 `0.214`（纯 `P v1`）/ `0.270`（合体），远未吃透序列位置与 3D 结构信息。

---

## 2. 按“4 层造房子框架”推进 `P v2` 具体改造清单

| 层级 | `P v1` 查实的硬伤 | `P v2` 对应改造方案 | 落地文件 |
| :--- | :--- | :--- | :--- |
| **第 1 层：看零件**<br>（头尾封帽与非天然侧链） | 1. 非标准残基全塌进 `<X>` 且 `q74` 硬编码成 `0.0`；<br>2. 头尾脂链/乙酰/酰胺没有独立分子建块；<br>3. `DBAASP` 的 91 种非天然 AA SMILES 未接入。 | 1. 序列两端强制挂真实 **`<CAP_N>` / `<LIPID>` 与 `<CAP_C>` 建块节点**（解析 `ACT/AMD/C4~C20脂链/Formyl/FITC/PEG/OtBu` 等）；<br>2. 非天然侧链改用 **SMARTS 真实带电识别 + 32 位 Morgan 分子指纹 + 16 维物化特征（共 48 维）**；<br>3. 本地直接从 `dbaasp_cards.sqlite` / `hemolytik2` / `dramp` 提取真实单体 SMILES 与键连。 | [schema_and_chem_v2.py](file:///C:/Users/%E8%91%A3%E4%BC%AF%E8%A8%80/Desktop/AI%20moringa/amp_mvp/p_pretrain/schema_and_chem_v2.py) |
| **第 2 层：画图纸**<br>（12–60 aa 立体双亲与线性语料） | 1. 硬限制 `len <= 11` 才算 3D，真实 12–40aa AMP **100% 零 3D 监督**（本地实测 `26–35aa` ETKDG 需 `25.4 s/分子`，硬拉会卡死）；<br>2. 缺天然线性短肽分布，跨 `APEXDB` 水土不服。 | 1. 对 `5–100 aa` **100% 序列毫秒级计算确定性 3D 螺旋/片层双亲剖面**（`100°/160°` 疏水矩、正电-疏水面相分离、手性破螺旋、首尾梯度、酶切密度 + **逐残基 4 维局部结构目标**）；<br>2. ETKDG 真三维几何温和放宽到 `<= 18aa / <= 165 重原子`；<br>3. 严格在 `Split-0 Test + APEXDB + Hemolytik2-heldout` 全防火墙（`BLOSUM45 < 0.60`）外补入 **DRAMP + Hemolytik2 天然线性与修饰肽无标签结构语料**。 | [build_corpus_v2.py](file:///C:/Users/%E8%91%A3%E4%BC%AF%E8%A8%80/Desktop/AI%20moringa/amp_mvp/p_pretrain/build_corpus_v2.py) |
| **第 3 层：刷题法**<br>（找茬对比 & 分抽屉防打架） | 1. 掩码预训练根本没考 `nterm/cterm` 端基恢复；<br>2. 四项生物回归头挤在同一个 `z_P` 上互抢，导致第 40 轮 `chymo_rho = -0.389`；<br>3. 端基改动在向量里只占万分之 1~2。 | 1. 新增 **端基帽 `<CAP_N>/<CAP_C>` 掩码恢复** 与 **逐残基局部双亲结构监督**；<br>2. 自动构建同骨架变体配对（仅差 N/C 帽、D-手性位置或成环），增加 **成对差分对比损失**（逼模型算出改这一下净电荷/LogP/TPSA/疏水矩变了多少）；<br>3. **三格分抽屉潜空间 `z_P = [z_chem(64) | z_struct(96) | z_bio(96)]`** + **各实验头独立注意力查询 + 不确定度加权**，禁止负迁移污染化学/结构底座。 | [model_residue_graph_v2.py](file:///C:/Users/%E8%91%A3%E4%BC%AF%E8%A8%80/Desktop/AI%20moringa/amp_mvp/p_pretrain/model_residue_graph_v2.py)<br>[train_p_v2.py](file:///C:/Users/%E8%91%A3%E4%BC%AF%E8%A8%80/Desktop/AI%20moringa/amp_mvp/p_pretrain/train_p_v2.py) |
| **第 4 层：交卷用**<br>（已完成本地定型） | 压缩 `PCA-48` 拼树模型导致信息损失。 | 保持“1 楼 `CorePhys` + 2 楼逐氨基酸 `Cross-Attention` 学增量”直接读取 `P v2` 的 `(z_P, tok_h)`，并原生输出逐残基敏感热图支持客户分析报告。 | [eval_layer4_interface.py](file:///C:/Users/%E8%91%A3%E4%BC%AF%E8%A8%80/Desktop/AI%20moringa/amp_mvp/ea_data/eval_layer4_interface.py) |

---

## 3. 云端前检查表、操作步骤与通关门槛

### 云端启动前（已全部在本地跑通验证）
- [x] 第 4 层本地评测定型（[ea_layer4_eval.json](file:///C:/Users/%E8%91%A3%E4%BC%AF%E8%A8%80/Desktop/AI%20moringa/amp_mvp/ea_data/results/ea_layer4_eval.json)）
- [x] `schema_and_chem_v2.py` 单元测试通过（SMARTS 电荷、1-NAL/2-NAL 指纹、头尾端基节点、脂链解析、D-氨基酸位置敏感度）
- [x] `build_corpus_v2.py` 本地多进程、防火墙隔离与 `DBAASP SMILES` 100% 2D 覆盖验证通过（`Split-0 Test / APEXDB / Exp2` 0 泄漏，自动配对成对对比样本）
- [x] `train_p_v2.py` + `extract_p_v2_bank.py` + `eval_layer4_interface.py --p-version v2` 本地 CPU 冒烟全链路打通（[test_p_v2_local.py](file:///C:/Users/%E8%91%A3%E4%BC%AF%E8%A8%80/Desktop/AI%20moringa/amp_mvp/p_pretrain/test_p_v2_local.py)）

### 上云单卡运行流程（仅需把本地增量打包上传并跑 3 条命令）
1. **待上传文件**（总计约 88.5 MB，不含任何登录凭据）：
   - 代码（5 个文件）：`amp_mvp/p_pretrain/{schema_and_chem_v2.py,model_residue_graph_v2.py,build_corpus_v2.py,train_p_v2.py,extract_p_v2_bank.py}`
   - 本地增量数据（6 个文件）：`amp_mvp/ea_data/raw/{dbaasp_cards.sqlite,hemolytik2_complete.csv,dramp_general.txt,dramp_specific.txt,apexdb.csv}` + `amp_mvp/ea_data/processed/ea_peptides.parquet`
2. **云端构库（CPU 多核约 10–15 分钟）**：
   `python -u build_corpus_v2.py --ea-raw /root/autodl-tmp/amp_p_v2/ea_raw --ea-proc /root/autodl-tmp/amp_p_v2/ea_proc --cloud-raw /root/autodl-tmp/amp_p/data/raw --hf-cache /root/autodl-tmp/hf_cache --out-npz /root/autodl-tmp/amp_p_v2/cache/unified_p_v2_corpus.npz --etkdg-max-heavy 165 --workers 16`
3. **云端 GPU 预训练（单卡约 1–1.5 小时，40 轮）**：
   `python -u train_p_v2.py --corpus /root/autodl-tmp/amp_p_v2/cache/unified_p_v2_corpus.npz --ckpt-dir /root/autodl-tmp/amp_p_v2/checkpoints --results-dir /root/autodl-tmp/amp_p_v2/results --epochs 40 --steps-per-epoch 450 --batch-size 128 --pair-batch-size 32 --n-layers 8`
4. **直接在云端 GPU 上一步抽完 E/A 向量库（省去本地重算，约 30 秒）**：
   `python -u extract_p_v2_bank.py --ckpt /root/autodl-tmp/amp_p_v2/checkpoints/p_v2_encoder_best.pt --peptides /root/autodl-tmp/amp_p_v2/ea_proc/ea_peptides.parquet --dbaasp-sqlite /root/autodl-tmp/amp_p_v2/ea_raw/dbaasp_cards.sqlite --out-dir /root/autodl-tmp/amp_p_v2/ea_out --n-layers 8 --batch-size 128`
5. **拉回本地并关停云主机，本地一条命令验货**：
   把云端的 `p_v2_encoder_best.pt`、`pretrain_v2_summary.json`、`ea_z_p_v2.npz`、`ea_tok_h_v2_fp16.npy`、`ea_tok_h_v2_res_lens.npy` 拉回本地对应目录，然后本地运行：
   `amp_mvp\.venv\Scripts\python.exe -u amp_mvp\ea_data\eval_layer4_interface.py --p-version v2`

### 云端训完 `P v2` 后拉回本地接第 4 层验收的 5 项硬指标
1. `matched_ea_modification_pairs (n=2,896)`：**总分 >= 72.5%**（独立纯 `P v2` 明显超越 `P v1` 的 `58.0%`，缩小甚至追平老公式 `72.1%`），且手性平局数保持接近 `0`。
2. `DBAASP -> APEXDB` 跨实验室迁移：保持 `AUROC >= 0.77`，且 **独立 `P v2`（不依赖老公式）的活跃肽排序 `Sp` 从 `0.319` 大幅拉向 `0.48+`**，合体版明显超越老公式 `0.514`。
3. `few_shot_with_ea (250 / 600 peps)`：继续保持并扩大领先幅度。
4. 全量 Split-0 抗菌与溶血：纯 `P v2` 及合体版均明显超出 `P v1` 与老公式基线。
5. 预训练内部零负迁移崩坏：`val_chymo_rho` 全程保持稳健正值（告别 `-0.389`），`val_pair_delta_r2` 与 `val_cap_acc` 达到高准确度。
