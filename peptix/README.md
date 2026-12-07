# PeptiX 本地网站

站点包含批量肽排序、单条评估、局部变体比较和 Excel/CSV 导出。F24 使用 PepBD 材料条件 FiLM 进行 PS 模拟评分。其余已配置方向使用冻结 ESM-2 加独立分类头。PV1/PV2 是仓库中的独立研究流程。

## 本地运行

使用 Python 3.11 或以上、Node.js 和 npm，在仓库根目录运行：

```text
python -m pip install -r peptix/requirements.txt
npm --prefix peptix/frontend ci
npm --prefix peptix/frontend run build
python -m peptix.backend.server --host 127.0.0.1 --port 8768
```

打开 `http://127.0.0.1:8768`。站点的文件列确认和模型目录页面可在安装模型前使用。推理时增加 `--encoder-dir <ESM-2快照路径>`。编码器版本和文件校验值见 [PepBD 模型清单](../deliverables/Moringa-PepBD-20261126/src/psbinder/frozen/manifest.json)。F24 的任务头已随仓库提供。

分类方向需要项目已核验的本地 `peptide-platform-phase1` 模型目录。设置环境变量 `PEPTIX_PLATFORM_ROOT` 为该目录绝对路径。它应包含注册表、报告、归一化参数、任务头文件，以及用于证据显示的适用数据包。本站按报告检查文件的 SHA-256。仓库内随附的分类训练源码及汇总报告可用于定位这些资产。

此交付验证的是本地运行。请在本机设置外部服务凭据，项目源文件里无需填写。训练和模型结果的范围见 [交付索引](../docs/PEPTIX_RELEASE.md)。
