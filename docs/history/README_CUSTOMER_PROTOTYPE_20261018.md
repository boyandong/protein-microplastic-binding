# Material Match — 蛋白 × 微塑料材料测试助手

**PepBD 本地变化学习小试已完成：**用户授权后审查四库约232万条模拟记录，
在1,100条序列上比较四组模型。差分任务点估计改善但尚不显著，额外整体编码模块未获支持。
见 [本轮 protocol](docs/product/PEPBD_DELTA_PILOT_PROTOCOL.md) 与
[审查、结果及存储计划](docs/product/PEPBD_DELTA_PILOT_RESULTS.md)。没有上传或删除原始数据。

**2026-10-16 后端进展：**已完成真实 ESM-2 + 小型神经网络的首轮序列实验，
但未通过预注册门槛，亦未复现 C0 候选阳性倾向；客户界面仍使用原规则，不能称为已验证深度预测器。
见 [冻结协议](docs/product/SEQ_PS_01_PROTOCOL.md) 与 [结果](docs/product/SEQ_PS_01_RESULTS.md)。

输入实际蛋白序列、颗粒状态和简单环境条件，得到一份考虑客户约束的材料测试清单。
目标是减少无效测试，帮助客户决定下一步。当前版本是**本机决策支持原型**；推荐效果
尚未经过独立实验验证，不输出吸附概率、吸附量或去除率。

## 本机启动

Python 3.10+；客户入口仅使用标准库，无需 GPU 或服务器。

```powershell
./run_customer.ps1
# 浏览器打开 http://127.0.0.1:8765
```

或：

```powershell
$env:PYTHONPATH = "src"
python -B -m psbinder serve --port 8765
python -B -m psbinder recommend examples/customer_request.json --out-dir outputs/customer_demo
python -B -m psbinder recommend inputs/query_001.fasta --ph 7 --ionic-strength-m 0.01 --diameter-um 1
python -B -m psbinder catalog
python -B -m psbinder validate-evidence
```

界面支持单条序列/FASTA、材料选择、粒径、表面修饰、pH、盐浓度、最多组合数；可补充
材料可获得性、相对成本、实测 ζ 电位、缓冲液、浓度、温度和时间。客户名称不替代实际
序列。示例使用历史 query_001 候选序列，不宣称它是已验证的天然全长 C0HKC5 构建。

## 得到什么

- 建议先测的材料，或最少需要补充的信息；相同依据下允许并列。
- 每种材料的推荐理由、客户安排理由、证据来源和条件缺口。
- 电性未知时的符号情景检查，明确是工程假设，不是置信区间。
- CLI 导出 `report.html`、`recommendation.json`、`shortlist.csv`；界面可下载 JSON。
- 输入、序列、证据库与材料库的指纹，支持重现判断。

仅监听 127.0.0.1，不向外部发送序列，不自动保存请求。导出文件包含输入序列；是否
保存由客户决定。这个本机服务不是已部署的公共 SaaS。

## 如何推荐

1. 规范化实际序列与材料状态，保留未知；无修饰不等于电中性。
2. 匹配已核验证据的蛋白、端点、表面、粒径、环境与构建序列。
3. 分别展示实验依据与未验证的组成兼容性先验。
4. 检查电性假设是否改变兼容性分组。
5. 按依据分组选择可获得的组合；客户成本只用于同组安排。

初始库只有一条已核验的定性吸附记录与三个来源，不是通用训练集。2 μm PS 论文
中的颗粒带 terminal sulfate groups，不能冒充无修饰颗粒证据。不导入未核验的旧
observations、BAD 组内浓度百分位、蛋白冠富集或模拟能量作为直接吸附标签。
参见 [数据审计](docs/product/DATA_AUDIT.md)。

## 验收

```powershell
python -B -m pytest tests -q -p no:cacheprovider
python -B tools/customer_verify_snapshot.py
```

[SCIENTIFIC_SPEC.md](SCIENTIFIC_SPEC.md) 冻结推荐规则与验证门槛。需要多蛋白、多材料
的独立实验，比较固定预算下的简单特征、材料固定顺序和随机基线，才能升级为经过
验证的推荐工具。`tools/customer_evaluate.py` 用于真实验证面板，不能把示例或合成数据
当成科学证据。

## 项目结构

| 路径 | 角色 |
|---|---|
| `src/psbinder/product/` | 客户请求、证据匹配、推荐、报告、HTTP 界面 |
| `src/psbinder/product/resources/` | 可打包的材料、证据与来源库 |
| `SCIENTIFIC_SPEC.md` | 当前产品契约与验证边界 |
| `SESSION_HANDOVER.md` | 产品重构交接 |
| `docs/product/` | 迁移记录、数据审计、历史完整性快照 |
| 其他 `src/psbinder/`、`tools/stage*`、`tools/pm*` | 历史科研代码 |
| `config/`、历史 `outputs/` | 冻结科研协议与实验产物 |

原 `rank`、`rank-v1`、`evidence`、`ledger`、`env`、`validate` 命令继续可用，按需加载
历史模块。[原 V3 README](docs/history/README_V3.md) 已归档；其阶段状态和测试计数不是
当前产品事实。Gate P/P2 已 CLOSED/PARK，PM-1 已执行并 FAIL，B3 已停止联系。
