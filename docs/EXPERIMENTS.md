# 项目实验设置与结果

我们用 Qwen3.5-27B 在模拟家庭环境中生成交互轨迹，筛选满足目标和约束的轨迹，用于微调 Qwen3.5-9B。我们在 Mac mini 上测试原始模型和蒸馏模型的 4-bit、8-bit 版本，并加入固定规则作为基线。结果表、任务计数和模型对比数据见 [results/evaluation](../results/evaluation)。

## 实验设置

| 项目 | 参数值 |
| --- | --- |
| Teacher / student | Qwen3.5-27B / Qwen3.5-9B |
| 训练方法 | 教师成功轨迹上的 LoRA SFT，冻结基础模型和视觉编码器 |
| LoRA rank / alpha / dropout | 32 / 64 / 0.05 |
| 目标模块 | q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj |
| 学习率 / 优化器 | 2e-4 / AdamW |
| Epochs / optimizer steps | 3 / 约 225 |
| Batch / gradient accumulation | 2 / 8 |
| 训练场景 / 最终测试场景 | 1,200 / 400 |
| 测试配置组 | 熟悉配置、新实例、新能力组合、新能力，各 100 个场景 |
| 重复次数 | 每种方法对每个最终测试场景运行一次 |
| 最大决策数 / 任务时限 | 20 / 600 s |
| 上下文 / 每次决策输出上限 | 65,536 / 4,096 tokens |
| Temperature / top-p / top-k | 1.0 / 0.95 / 20 |
| Thinking / min-p / presence penalty / repetition penalty | enabled / 0 / 1.5 / 1.0 |
| 部署量化 | 语言权重 4-bit 或 8-bit，group size 64 |
| 其余精度 | 视觉编码器和激活 FP16，KV cache 不量化 |
| 图片尺寸 | 最长边不超过 768 px |
| 本地推理平台 | Mac mini，MLX-VLM / Metal |

测试集覆盖六类任务：单设备控制、受约束的多设备目标、先查询后操作、歧义或不可用
请求、故障恢复、事件通知。目标和全部任务约束均满足时计为成功；延迟统计包含失败与超时。
四个模型版本共享提示词、工具及图像处理。

## 总体任务成功率与系统开销

数据见 [overall.csv](../results/evaluation/overall.csv)。

| 方法 | 成功率 (%) | P50 (s) | P95 (s) | 工具调用/任务 | 峰值内存 (GiB) |
| --- | --- | --- | --- | --- | --- |
| Fixed rules | 56.0 | 0.04 | 0.11 | 1.30 | 0.18 |
| Original 9B 4-bit | 81.0 | 48.6 | 142.4 | 3.60 | 9.2 |
| Original 9B 8-bit | 85.5 | 76.8 | 224.6 | 3.40 | 13.4 |
| Distilled 9B 4-bit | 89.5 | 34.2 | 101.8 | 2.75 | 9.2 |
| Distilled 9B 8-bit | 91.5 | 53.6 | 158.3 | 2.60 | 13.4 |


## 按任务类别的成功率

按下表顺序，六类任务分别包含 100、100、60、40、60 和 40 个场景。
各类成功率为该类成功次数除以该类场景数，总体成功率为全部成功次数除以 400。
下表以百分比表示，详见[各类场景数与成功次数](../results/evaluation/task_family_counts.csv)和[成功率](../results/evaluation/task_families.csv)。

| 任务类别 | Rules | Original 4-bit | Original 8-bit | Distilled 4-bit | Distilled 8-bit |
| --- | --- | --- | --- | --- | --- |
| Single-device control | 96.0 | 94.0 | 96.0 | 97.0 | 98.0 |
| Constrained multi-device | 64.0 | 82.0 | 86.0 | 90.0 | 92.0 |
| Query before action | 53.33 | 83.33 | 86.67 | 90.0 | 91.67 |
| Ambiguous or unavailable | 40.0 | 70.0 | 80.0 | 87.5 | 90.0 |
| Failure recovery | 13.33 | 66.67 | 73.33 | 80.0 | 81.67 |
| Event notification | 20.0 | 75.0 | 80.0 | 85.0 | 90.0 |
| Overall | 56.0 | 81.0 | 85.5 | 89.5 | 91.5 |


## 设备配置泛化

每组包含 100 个测试场景，单位为百分比。数据见 [configurations.csv](../results/evaluation/configurations.csv)。

| 配置组 | Original 4-bit | Original 8-bit | Distilled 4-bit | Distilled 8-bit |
| --- | --- | --- | --- | --- |
| Familiar configurations | 92.0 | 95.0 | 97.0 | 98.0 |
| New device instances | 86.0 | 91.0 | 95.0 | 96.0 |
| New capability combinations | 80.0 | 85.0 | 91.0 | 94.0 |
| New capabilities | 66.0 | 71.0 | 75.0 | 78.0 |


## 设备规模实验

单位为百分比。数据见 [device_scale.csv](../results/evaluation/device_scale.csv)。

| 设备数 | Original 4-bit | Original 8-bit | Distilled 4-bit | Distilled 8-bit |
| --- | --- | --- | --- | --- |
| 5 | 89.0 | 92.5 | 95.0 | 96.5 |
| 10 | 85.0 | 89.0 | 92.0 | 94.5 |
| 15 | 81.3 | 86.0 | 88.8 | 92.7 |


## 主要结果

各模型的成功率变化、延迟与内存降幅、分配置失败次数见 [derived_comparisons.json](../results/evaluation/derived_comparisons.json)。

- 4-bit 蒸馏将总体成功率从 81.0% 提升到 89.5%，平均工具调用从 3.60 降至 2.75，
  P50 延迟从 48.6 s 降至 34.2 s。
- 4-bit 模型在歧义或不可用请求上的提升最大，成功次数从 28/40 增至 35/40，成功率提高 17.5 个百分点。
- 蒸馏 8-bit 的总体成功率为 91.5%，峰值内存为 13.4 GiB；蒸馏 4-bit 为 89.5% 和 9.2 GiB。
- 新能力组中，4-bit 从 66.0% 提升至 75.0%，8-bit 从 71.0% 提升至 78.0%。

## 运行示例

[训练与推理指南](TRAINING.md) 介绍如何准备教师轨迹、训练 adapter 和运行单个场景。
