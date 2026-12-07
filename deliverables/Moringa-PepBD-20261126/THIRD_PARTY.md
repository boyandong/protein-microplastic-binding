# 第三方来源和分发说明

- ESM-2 编码器由 Meta 发布，Hugging Face 将历史 `facebook` 地址重定向到 `biohub`，固定版本的模型页标注 MIT。接收方从上游取得编码器。此包随附的是项目训练的任务头。 [ESM-2 固定版本](https://huggingface.co/biohub/esm2_t12_35M_UR50D/tree/6fbf070e65b0b7291e7bbcd451118c216cff79d8)
- PepBD 方法和分数工作簿分别来自两篇上游论文。数据应从上游取得并遵循其条款。此包的演示样本由合成序列构成。 [PepBD 方法论文](https://doi.org/10.1021/acs.jpcb.3c04319) · [工作簿来源论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC11771220/)
- 材料测试助手的文献来源与公开的参考记录见 `src/psbinder/product/resources/sources.json` 和 `evidence.json`。文献链接用于溯源。
- 项目源码仓库未提供统一许可证。此审阅包沿用项目的研制与审阅用途，公开分发前需由权利方明确代码与项目训练权重的许可。
