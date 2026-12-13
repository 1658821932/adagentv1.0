# AD-Agent 论文实验｜闭环评测标准

归档版本 v1.1 · 2026-12-12 18:58（北京时间）· 适用于 VADv2 Base、微调模型和消融实验

**论文主表使用 WE NavTest Failures 全部 288 个场景，在 Reactive（R）模式下评测。所有模型的评测推理种子统一为 `seed=0`，不随机抽取测试场景。**

## 1. 评测窗口

采样频率为 2 Hz。总帧数包含 4 帧历史输入，模型在第 3 帧接管（从 0 编号）。

| 场景 | 数量 | 总帧数 | 闭环驾驶 | 用途 |
|---|---:|---:|---:|---|
| 测试集 | 288 | 12（0–11） | 8 步，4 秒 | 论文主表、模型对比 |
| 训练集原始场景 | 632 | 16（0–15） | 12 步，6 秒 | Base 评分与分析 |
| 训练集合成场景 | 按实验确定 | 16（0–15） | 12 步，6 秒 | 合成效果分析 |

纯评测关闭逐帧训练奖励。训练集抽样、模型训练、仿真和推理全部统一为 `seed=0`。不将训练集 6 秒分数与测试集 4 秒分数直接比较。

## 2. 指标与计算

主指标为**平均 PDMS** 和 **SR（%）**。同时报告 NC、DAC、EP、TTC、C 的逐场景均值，均为越高越好。

| 指标 | 含义 | 在单场景 PDMS 中的作用 |
|---|---|---|
| NC | 无自车责任碰撞 | 乘法项 |
| DAC | 可行驶区域合规性 | 乘法项 |
| EP | 自车行驶进度 | 权重 5 |
| TTC | 碰撞时间安全性 | 权重 5 |
| C | 驾驶舒适性 | 权重 2 |

**单场景 PDMS** = NC × DAC × (5 × EP + 5 × TTC + 2 × C) / 12

**平均 PDMS** = 288 个场景的单场景 PDMS 之和 / 288

**SR** = (PDMS > 0 的场景数 / 288) × 100%

先逐场景计算，再取平均；不能将各分项均值代入单场景公式。SR 是本实验定义的正分场景占比，不是仿真运行成功率。PDMS 为 0 的场景必须保留。分数保留 5 位小数，SR 保留 2 位小数，仅在最终展示时舍入。

## 3. 结果验收与可比性

- 逐项对照测试清单，要求 288 个唯一场景 ID 完全匹配、288 次仿真全部完成。排除 `overall_average` 等汇总行；缺失、重复或运行失败时，不发布全量结果。
- 核对分项与总分均在 0–1 之间且为有限数。用 CSV 分项复算单场景 PDMS，绝对误差须小于 0.000011。
- 对比模型固定场景、R 模式、窗口、推理种子和图像预处理。NR 模式、Downsample(2) 预处理或不同评测窗口的结果另列。固定种子不保证 GPU 运算逐位一致。
- 每次保留权重与配置哈希、代码版本及实际脚本快照、测试清单、运行日志、逐场景 CSV 和汇总结果。
- 若训练集合成使用过测试失败案例作为参考，论文中应披露其用途，不将该结果表述为完全独立的盲测。

## 4. 论文结果表格式

| 模型 | 场景数 | PDMS ↑ | SR (%) ↑ | NC ↑ | DAC ↑ | EP ↑ | TTC ↑ | C ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| VADv2 Base (ep8) | 288 | 待验收 | — | — | — | — | — | — |

## 5. 正式入口与配置追溯

只维护下方 `scripts` 目录中的正式评测入口。Base 指定 `--base`，微调模型不传该参数，使用 [e2e_vadv2_50pct_rlft_rare_rollout.py](file:///inspire/hdd3/project/intelligent-driving-agent/public/workspace/ghc/adagent/mcp_servers/worldengine/core/projects/AlgEngine/configs/worldengine/e2e_vadv2_50pct_rlft_rare_rollout.py)。模型配置从 AD-Agent 仓库内读取，仿真与推理程序仍由外部 WorldEngine 执行。实验目录的启动脚本调用正式入口，负责记录和验收，不另写评分逻辑。

**历史一致性核查**：与 [历史 Base 配置](file:///inspire/hdd3/project/intelligent-driving-agent/public/workspace/ghc/adagent/outputs/experiments/verify_base_old_scale_288/e2e_vadv2_50pct_old_scale.py) 对比，解析后的模型、测试管线、图像归一化、测试数据和仿真参数一致。仿真运行记录只在任务名与路径上不同。历史 PDMS 0.61296、SR 73.26%（211/288）仅供复现对照，不是本次结果。

**排除记录**：使用 Downsample(2) 的首次运行已停止并[标记作废](file:///inspire/hdd3/project/intelligent-driving-agent/public/workspace/ghc/adagent/outputs/experiments/paper_base_ep8_R12_20261212/EXCLUDED.txt)。本次仅使用下方记录对应的独立重跑目录。


- 权重：[e2e_vadv2_50pct_ep8.pth](file:///inspire/hdd3/project/intelligent-driving-agent/public/workspace/ghc/WorldEngine/data/alg_engine/ckpts/e2e_vadv2_50pct_ep8.pth) · SHA-256：`3f8efa98c9874c54ad1e8e547136cf6f4c92fd2c24454d4dbe39b538e8c64b98`
- Base 推理配置：[e2e_vadv2_50pct.py](file:///inspire/hdd3/project/intelligent-driving-agent/public/workspace/ghc/adagent/mcp_servers/worldengine/core/projects/AlgEngine/configs/worldengine/e2e_vadv2_50pct.py)。训练与评测统一使用 `LoadMultiViewImageFromFilesInCeph` → `ScaleMultiViewImage3D(scale=0.5)`，不使用 `Downsample(2)`。Base 使用正式入口的 `--base` 选项。
- 正式评测入口：[run_eval288_only.py](file:///inspire/hdd3/project/intelligent-driving-agent/public/workspace/ghc/adagent/scripts/run_eval288_only.py) · 本次启动脚本：[launch.py](file:///inspire/hdd3/project/intelligent-driving-agent/public/workspace/ghc/adagent/outputs/experiments/paper_base_ep8_R12_scale05_seed0_20261212/launch.py) · 参数记录：[run.json](file:///inspire/hdd3/project/intelligent-driving-agent/public/workspace/ghc/adagent/outputs/experiments/paper_base_ep8_R12_scale05_seed0_20261212/run.json)
