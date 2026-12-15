# 本地智能家居 Agent

我们使用 MLX-VLM 在 Apple Silicon Mac 上运行 Qwen3.5-9B。Agent 根据用户请求或门铃事件查询设备、调用工具并处理执行反馈。仓库提供模拟环境、LoRA 训练脚本、推理入口和[实验结果](docs/EXPERIMENTS.md)。

## 快速开始

训练和推理脚本可直接接收模型目录和 JSONL 文件路径。

模型目录需包含权重、`config.json`、tokenizer 和 processor 文件。

```sh
uv sync --python 3.12 --extra train
uv run python train.py --model /path/to/model --data /path/to/train.jsonl --output adapters/home-agent
uv run python inference.py --model /path/to/model --adapter adapters/home-agent --data /path/to/input.jsonl --output runs/predictions.jsonl
```

训练的 `--output` 可省略，会生成独立输出目录。推理也可省略 `--model`，从 adapter
保存的训练配置读取基础模型路径。原始模型推理不传 `--adapter`。

数据每行一个 JSON 对象。例如：

```json
{"messages":[{"role":"user","content":"Turn on the lamp."},{"role":"assistant","content":"OK."}]}
```

支持完整多轮 `messages`（自动监督每一条 assistant）、`prompt/completion`、工具调用
与图片。工具调用数据需带 `tools`；图片使用 `images` 列表和 content 中的 image 占位符。
推理输入若包含末尾 assistant 标准答案，会移除它后再生成，输出另存 JSONL。
详细格式、参数和高级配置见 [docs/TRAINING.md](docs/TRAINING.md)。

## 项目实验结果

我们使用 Qwen3.5-27B 生成教师轨迹，对 Qwen3.5-9B 进行 LoRA SFT，并比较原始和蒸馏
模型的 4-bit / 8-bit 部署。训练集包含 1,200 个场景，最终测试集包含 400 个场景。
下表统计全部测试场景，延迟包括失败和超时任务。

| 方法 | 成功率 (%) | P50 (s) | P95 (s) | 工具调用/任务 | 峰值内存 (GiB) |
| --- | --- | --- | --- | --- | --- |
| Fixed rules | 56.0 | 0.04 | 0.11 | 1.30 | 0.18 |
| Original 9B 4-bit | 81.0 | 48.6 | 142.4 | 3.60 | 9.2 |
| Original 9B 8-bit | 85.5 | 76.8 | 224.6 | 3.40 | 13.4 |
| Distilled 9B 4-bit | 89.5 | 34.2 | 101.8 | 2.75 | 9.2 |
| Distilled 9B 8-bit | 91.5 | 53.6 | 158.3 | 2.60 | 13.4 |

在 400 个测试场景中，蒸馏后的 4-bit 和 8-bit 模型分别完成了 358 和 366 个任务。
详见[实验设置与结果](docs/EXPERIMENTS.md)、[各类任务的场景数与成功次数](results/evaluation/task_family_counts.csv)
和[完整结果数据](results/evaluation)。

## 集成测试

小型 Qwen3.5 模型的集成测试覆盖文本和图片输入、梯度更新、adapter 保存与重载、视觉权重冻结。测试摘要见 [docs/verification.json](docs/verification.json)。

依赖固定在 `uv.lock`。PyTorch/torchvision 是官方 Qwen processor 的初始化依赖，
模型前向、反向和优化器均使用 MLX。

## 安装和检查

需要 Python 3.10+。从本目录运行：

```sh
uv sync --extra dev
uv run pytest
uv run home-agent inspect examples/movie.json
```

## 本地模型推理

MLX-VLM 用于 Apple Silicon Mac。模型路径可以是本地 MLX 模型目录或 Hugging Face ID；
使用远程 ID 时，MLX-VLM 会按需下载权重。基础安装和参考回放不会加载或下载模型。

```sh
uv sync --extra dev --extra mlx
uv run home-agent run examples/movie.json --backend mlx --model /path/to/qwen3.5-9b-mlx
```

支持 `--adapter /path/to/adapter`、`--no-thinking`、`--max-tokens`、`--context-tokens`、
`--max-decisions` 和 `--timeout`。默认最多 20 轮决策、600 秒、每轮 4,096 输出 token。

后端使用模型原生 chat template，传入工具 schema、多轮调用和工具反馈；解析原生调用、
Qwen JSON `<tool_call>` 和 XML `<function=...>` 格式。
本地生成在 token 流边界检查超时；模型加载不计入任务预算，prefill 等底层计算可能延后
返回控制权。运行时会丢弃超时后产生的命令，避免继续改变状态。

也提供标准库实现的 OpenAI 兼容客户端，可连接自己部署的教师或学生模型服务：

```sh
uv run home-agent run examples/movie.json --backend openai \
  --base-url http://127.0.0.1:8000/v1 --model your-served-model
```

需要密钥时设置环境变量 `HOME_AGENT_API_KEY`，无需把密钥写进场景或命令参数。
该客户端只发送标准采样字段；thinking、top-k、min-p、repetition penalty 在服务器端配置。
客户端可以检查服务返回的 token usage；服务未返回 usage 时，完整上下文限制由服务配置保证。

## 摄像头和门铃

门铃输入是结构化设备事件，无需声音分类。图像准备见 [examples/assets/README.md](examples/assets/README.md)。

```sh
uv run home-agent run examples/doorbell.json --backend mlx --model /path/to/qwen3.5-9b-mlx \
  --camera-dark /path/to/dark.jpg --camera-lit /path/to/lit.jpg
```

摄像头根据灯光状态选择图片；backend 加载真实像素后送入模型。门磁使用设备查询结果。
`notify_user` 只在本地记录模拟通知，不发送邮件、短信或控制真实设备。

可以用 `--backend replay --script examples/reference/doorbell.json` 检查图像和通知链路，
仍需提供图片。回放通知明确标注未执行视觉理解。

## 场景格式与新能力

场景 JSON 包含输入、设备、可选故障/摄像头/新工具，以及仅检查器可见的 `checks`。
设备 ID、名称、房间、能力和参数范围在运行时公开；实时状态由工具查询。
状态修改省略的字段保持原值；参数越界、离线、只读和注入的忙碌错误不会部分修改状态。
自定义能力见 [custom_capability.json](examples/custom_capability.json)。

`checks` 是开发用的结构检查：终止类型、目标状态、全过程保护约束、通知数和必要工具。
它不要求逐步复刻参考轨迹，也不评价自然语言描述的视觉准确性或澄清问题的语义质量。


Agent 使用 `finish_task` 区分完成、澄清、不可用和失败。普通无工具的最终文本按完成处理；
`finish_task` 必须单独调用。trace 的 `tool_calls` 包括查询、控制、通知和 `finish_task`，
`decisions` 统计模型调用，两者分别记录。

输入、完整对话、工具结果、每次操作前后状态、结束原因和检查结果保存在 `runs/*.json`。
图片仅保存本地路径与资产引用，不复制进 JSON；移动日志时需一并保留图片。
现有输出文件不会被覆盖。退出码：0 表示正常终止且结构检查未失败，1 表示任务/检查失败，
2 表示配置、文件或初始化错误。正常报告不可用或澄清也可以返回 0。

## 事件队列 API

```python
from home_agent.agent import Agent
from home_agent.backends import MLXBackend
from home_agent.queue import TaskQueue
from home_agent.scene import load_scene

queue = TaskQueue()
scene = load_scene("examples/doorbell.json")
queue.submit(scene)  # True
queue.submit(scene)  # False: 同一 event_id 已接收
agent = Agent(MLXBackend("/path/to/model"))
trace = agent.run_next(queue)
```

队列为 FIFO，去重覆盖该实例的整个生命周期，包括已消费事件。当前在内存中保存，
重启后不保留。每个场景创建独立模拟环境，适合隔离运行；持续运行的真实家居服务需要
后续接入持久状态与持久事件存储。

## 代码位置

| 文件 | 职责 |
| --- | --- |
| `scene.py` / `types.py` | 场景、设备、调用、反馈和轨迹结构 |
| `tools.py` / `environment.py` | 动态 schema、设备操作、错误和摄像头 |
| `agent.py` / `parsing.py` | 多轮执行、终止、超时和调用解析 |
| `backends.py` | MLX、本地/远程兼容接口、显式参考回放 |
| `queue.py` / `checks.py` | 事件去重、开发场景状态检查 |
| `cli.py` | 命令行和日志保存 |
| `sft_data.py` | 逐轮 SFT 数据、场景分组、工具/图像检查和 loss mask |
| `sft.py` | 训练配置、MLX-VLM LoRA SFT、adapter 保存和训练日志 |
