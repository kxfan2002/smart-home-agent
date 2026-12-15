# SFT 与 inference

使用 MLX-VLM 对 Qwen3.5-9B 做 LoRA 监督微调时，我们冻结基础权重和视觉编码器。推理时加载基础模型与 adapter，由 Agent 在模拟环境中调用设备工具。模型参数与评测结果见 [实验设置与结果](EXPERIMENTS.md)。

## 直接使用模型和数据路径

无需配置文件：

```sh
uv sync --python 3.12 --extra train
uv run python train.py --model /path/to/model --data /path/to/train.jsonl --output adapters/home-agent
uv run python inference.py --adapter adapters/home-agent --data /path/to/input.jsonl --output runs/predictions.jsonl
```

模型目录需是完整的 Hugging Face/MLX Qwen3.5 checkpoint，包含 processor/tokenizer
文件。训练的 `--output` 可省略，自动生成目录；推理的基础模型路径从 adapter 记录读取，
也可显式用 `--model` 覆盖。不加载 adapter 时，直接提供 `--model` 和 `--data`。

常用训练参数可直接传入：`--epochs`、`--batch-size`、`--gradient-accumulation-steps`、
`--learning-rate`、`--lora-rank`、`--lora-alpha`、`--lora-dropout`、`--max-seq-length`、
`--quantization-bits 4`、`--no-gradient-checkpointing`。设置 `--config` 时命令行参数优先。
推理支持 `--max-tokens`、`--temperature`、`--context-tokens`、`--timeout`。

## 准备 SFT 数据

可以提供单个 JSONL 文件，或包含 `train.jsonl` 和可选 `validation.jsonl` 的目录。
每行可以是完整多轮对话，程序按 assistant 轮次自动拆分，只使用当时已知的历史。
`sft prepare` 的逐轮输出带 `supervision: last_assistant_only`，不会再次拆分。
普通聊天无需 `tools`；工具调用数据的 schema 保存在
`tools`；图片路径按出现顺序保存在 `images`；图像占位符放在 user observation 中。
最后的 assistant 可以是原生 `tool_calls` 或普通文本回复。

纯文本也接受 `{"prompt":"问题","completion":"答案"}`。
图片示例：

```json
{"messages":[{"role":"user","content":[{"type":"image"},{"type":"text","text":"描述画面"}]},{"role":"assistant","content":"参考描述"}],"images":["images/frame.png"]}
```

图片路径相对于 JSONL 文件。`inference.py --data` 接受相同格式或只含输入的 messages，
并从上下文移除最后的 assistant 参考答案，输出实际生成结果、token 用量与结束原因。
该入口只生成模型输出；需要执行设备工具时，使用 `home-agent infer examples/movie.json`。

示例格式：

```json
{
  "id": "example-001",
  "scene_id": "scene-001",
  "messages": [
    {"role": "user", "content": "Turn on lamp_01."},
    {"role": "assistant", "content": "", "tool_calls": [
      {"id": "call_01", "type": "function", "function": {
        "name": "set_light", "arguments": {"device_id": "lamp_01", "power": true}
      }}
    ]}
  ],
  "tools": [{"type": "function", "function": {
    "name": "set_light", "description": "Set light power.",
    "parameters": {
      "type": "object",
      "properties": {"device_id": {"type": "string"}, "power": {"type": "boolean"}},
      "required": ["device_id", "power"], "additionalProperties": false
    }
  }}],
  "images": []
}
```

实际 JSONL 的每个对象占一行。需要保留已有 system 指令、多轮反馈和模型当时可见的
设备信息；上述内容只是格式示意，不是足够的训练集。

也可以把本项目的推理轨迹转成数据。使用教师模型运行 `infer` 得到日志后：

```sh
uv run home-agent sft prepare --traces runs/teacher --output data/sft
uv run home-agent sft validate data/sft
```

转换器按每个 assistant 决策生成一行，并只保留它之前的观察。成功轨迹中的
`DEVICE_BUSY` 反馈和后续恢复会保留。图片复制为最长边不超过 768 px 的无损 PNG，
数据目录可以整体移动。按 `scene_id` 分训练/验证，避免同一场景不同步骤跨 split。

转换器默认接收正常结束且通过结构检查的模型轨迹。开发时可用 `--allow-reference` 处理参考脚本，manifest 会记录来源。结构检查覆盖设备状态与工具执行，图像描述的准确性需要另行判断。旧日志若缺少 `tools` 字段，需重新生成。

## 配置与启动训练

```sh
uv sync --extra train --extra dev
uv run home-agent sft train --config configs/sft.json --dry-run
uv run home-agent sft train --config configs/sft.json
```

`--dry-run` 只验证文件、格式、数据划分和训练步数，不导入 MLX、不加载或下载模型，
也不验证实际 tokenizer 或显存是否足够。正式运行会先加载模型、检查所有样本的
token 长度、图片特征和 assistant loss mask，然后开始梯度更新。

配置文件中的 `data_directory`、`output_directory` 及以 `.`、`/`、`~` 开头的模型路径
相对于配置文件解析。示例使用官方 Hugging Face 模型 ID；正式运行会按需下载权重。
已有模型可以改成绝对本地路径。输出目录必须是新目录。

训练和推理共用原生 chat template。每条样本只对末轮 assistant 的 token 计算损失，之前的用户消息、assistant 回复、工具反馈与图片作为上下文。转换器保留教师的工具调用和可见回复，解析时移除 `<think>` 内容。训练器检查 token 前缀与 loss mask 是否对齐，遇到超长样本时会报错。

行为 SFT 默认使用 `enable_thinking: false`，使无推理文本的训练样本与生成前缀保持 token 对齐。推理时会读取 adapter 的设置。评测使用 thinking 模式，可以在推理命令中显式加入 `--thinking`。

训练示例默认每个 microbatch 包含 1 条样本，累积 16 次梯度。要使用实验中的微批量大小与梯度累积次数，可指定 `--batch-size 2 --gradient-accumulation-steps 8`。各数据分区中，每种媒体类型的样本数需能被 batch size 整除。训练器根据样本行数、batch size 和 epochs 计算步数，验证集用于计算 SFT loss。

`target_modules` 默认选择七类投影层，实际匹配的完整层名和可训练参数数量写入
`training_plan.json`。Qwen3.5 的线性注意力投影使用不同名称，默认没有额外扩展。
如调整列表，应查看该文件确认适配范围。代码会拒绝可训练的视觉权重或基础权重。

`quantization_bits: null` 保留所加载模型的权重精度。设置为 4 或 8 会在训练前量化基础权重以减少训练内存。部署时通过 `--model` 指定对应精度的模型目录。

## 保存与推理加载

训练目录包含：

```text
adapters.safetensors    # 可训练的 LoRA 权重
adapter_config.json    # MLX-VLM 保存的 rank、scale、目标层及基础量化信息
training_config.json   # 本项目训练配置
training_plan.json     # 实际样本、步数、匹配层与可训练参数
progress.jsonl         # SFT train/validation loss 日志
metrics.json           # 训练器最终输出
result.json            # 完成或失败状态
```

直接用 adapter 推理，不必先合并模型：

```sh
uv run home-agent infer examples/movie.json --backend mlx --adapter adapters/home-agent
```

本项目保存的 `training_config.json` 可提供基础模型路径与 thinking 设置；也可以
显式传入 `--model`、`--thinking` 或 `--no-thinking`。外部 adapter 需要手动指定模型。
加载 adapter 后由 MLX-VLM 切换为 eval 模式，关闭训练 dropout。

实现绑定 `mlx-vlm==0.8.4`，训练额外依赖通过同一个包的 `[train]` extra 安装。
使用小型随机初始化 Qwen3.5 的集成测试覆盖图像输入、权重更新、adapter 保存重载和推理，详见 [verification.json](verification.json)。
