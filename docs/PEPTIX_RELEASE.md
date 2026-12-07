# PepBD 与 PeptiX 交付索引

此交付基于 `ee84d118b6a94629fad2410cdd5b961dd6bfebee`，新增微塑料推理包、PeptiX 源码和 PV1/PV2 研究代码。原论文和已冻结实验保留在其原目录。

| 模块 | 入口 | 内容 |
|---|---|---|
| PepBD 微塑料 FiLM | [独立推理包](../deliverables/Moringa-PepBD-20261126/README.md) | 冻结 ESM-2 版本、FiLM 源码、三个项目任务头、归一化参数、校验清单、命令行和测试。独立推理包的排序入口针对 PS。 |
| PV1/PV2 | [研究代码](../amp_mvp/README.md) | 残基编码、预训练、QMAP 下游 FiLM 及 Layer 4 E/A 对照代码和汇总结果。研究脚本保留原实验参数和历史运行目录假设。 |
| F04 抗寄生虫 | [PV1 分类复训脚本](../tools/train_pv1_f04.py)、[对照报告](../deliverables/peptide-platform-phase1/runs/f04_pv1_20261207/report.json) | 使用冻结 PV1 的独立对照。网站当前分类路由加载 ESM-2 任务头。 |
| PeptiX 前后端 | [本地运行说明](../peptix/README.md) | React/Vite 界面、Python 后端、任务目录、训练源码、锁文件和测试。 |

GitHub 包含源码和汇总指标。项目内部工作簿、临时服务器记录、第三方原始训练集、通用 ESM-2 编码器和新增训练权重由本地资产管理。PepBD 推理包重复引用的冻结头与父版本已公开的文件按字节一致。

研究复跑使用原实验的输入资产与依赖。PV1 检查点放在 `amp_mvp/p_pretrain/checkpoints/p_encoder_best.pt`，PV2 放在同目录的 `p_v2_encoder_best.pt`。QMAP 缓存放在 `amp_mvp/cache/`，按 `amp_mvp/prepare_cache.py` 的配置取得输入。PV1 F04 另需原 F04 的 `bundle.json`、`splits.json` 和 `predictions.csv`。构建语料及训练的路径参数见对应脚本 `--help`。
