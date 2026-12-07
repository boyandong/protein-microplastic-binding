# Moringa / PepBD 代码审阅包

本包包含两个独立入口。材料测试助手根据文献证据和规则生成测试建议，支持本机网页与命令行。冻结模型离线计算 PS 的 PepBD 模拟分数，用于候选排序。模型分数仅在 PS 内排序，分数越低越优先。实验吸附量、去除率和概率需要独立实验或校准。

## 安装和材料测试助手

进入本文件所在目录，使用 Python 3.11 或以上版本。推荐在独立虚拟环境安装。

```sh
python -m pip install .
psbinder recommend examples/customer_request.json --out-dir outputs/customer_demo
psbinder validate-evidence
psbinder serve --port 8765
```

命令行生成 HTML、JSON 和 CSV 报告。打开 `http://127.0.0.1:8765` 可使用本机网页。

| HTTP 接口 | 用途 |
| --- | --- |
| `GET /` | 打开本机网页 |
| `GET /health` | 查看服务状态 |
| `GET /api/catalog` | 获取材料目录 |
| `POST /api/recommend` | 提交推荐请求，字段示例见 [customer_request.json](examples/customer_request.json) |

推荐请求使用 `Content-Type: application/json`，上限 64 KiB。成功时返回 JSON。输入校验失败时返回 `400`，本机来源校验失败时返回 `403`，请求体大小超限时返回 `413`，媒体类型不符时返回 `415`。服务默认且固定监听 IPv4 回环地址，接受同源请求。服务端以请求内存处理序列，无 API 密钥、外部推理服务或请求持久化。网页上的文献链接由用户主动打开。

## 冻结模型推理

包内包含项目的三个冻结任务头、归一化参数及 SHA-256 清单。另行获取 ESM-2 固定版本的五个文件后，将其放在同一目录。安装推理依赖后可使用以下命令。已验证的 CPU 环境为 Python 3.11.13、NumPy 2.4.6、PyTorch 2.14.0+cpu、Transformers 5.17.0 和 safetensors 0.8.0。GPU 环境须安装与本机匹配的 PyTorch。

```sh
python -m pip install ".[inference]"
hf download --revision 6fbf070e65b0b7291e7bbcd451118c216cff79d8 --local-dir encoder biohub/esm2_t12_35M_UR50D config.json model.safetensors special_tokens_map.json tokenizer_config.json vocab.txt
psbinder-rank --fasta examples/demo.fasta --encoder-dir encoder --out-dir outputs/demo --device cpu
psbinder-verify --fasta examples/demo.fasta --run-dir outputs/demo
```

使用独立的编码器目录，仅放置上面列出的五个文件。下载命令创建的 `.cache` 可保留。推理使用本地文件、逐项校验 SHA-256 并读取 safetensors 权重。可以通过 `--kind proteins` 或 `--kind peptides` 选择一种输入视图，默认两种都运行。[Hugging Face 固定版本](https://huggingface.co/biohub/esm2_t12_35M_UR50D/tree/6fbf070e65b0b7291e7bbcd451118c216cff79d8)

整条蛋白保留 X，不截断。12 肽按连续窗口提取，排除含 X 的窗口。两组均按完整序列去重，保留来源，标记 C/P。三种子分数取均值，按升序排名，同分按序列排序，每组最多输出 30 条。训练域为 PepBD 的 12 肽模拟记录，长蛋白和含 C/P 的序列属于外推。模型的输入只有序列和 PS 材料标识，无法区分 pH、盐度、粒径和表面修饰。输入 FASTA 由接收方自行提供。

输出目录包含排序 CSV、带 SHA-256 的分片、完成标记以及输入和模型清单。运行中断后，用同一输入和环境续跑。程序会复用校验通过的已写入分片，重新生成中断前尚未写完校验摘要的分片。异常退出若留下 `.ranking.lock`，确认该目录的排序进程已结束后删除这一标记，再使用同一条命令继续。全蛋白组排序需要为去重集合与分片预留内存和磁盘空间。不同硬件和软件版本的数值可有微小差异。

校验命令核对模型资产、FASTA 覆盖范围、分片摘要和排序表，可单独安装 `.[verify]`，无需编码器或 GPU。上一审阅版生成的格式 1 可核对序列覆盖及排序表。新版排序程序需要新输出目录。

## 来源、验证和分发范围

- `src/psbinder/frozen/` 是 ESM-MATERIAL-MAIN-100K-V1 的推理资产。清单与任务头文件沿用原始冻结版本。排序和本机接口可独立运行。
- `reference/` 保留训练主模型所用的历史 runner 和配置快照供审阅。重跑需要原始 PepBD 工作簿、冻结划分、上游试验清单、特征缓存和原始工具链。此包的可复现范围是冻结推理和示例操作。
- [第三方来源和分发说明](THIRD_PARTY.md) 记录项目的来源和许可状态。压缩包供指定收件人审阅。公开发布前须确认项目代码和任务权重的分发许可。

```sh
python -m pip install ".[test]"
python -m pytest tests -q
```
