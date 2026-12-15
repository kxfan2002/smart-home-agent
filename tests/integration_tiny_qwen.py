"""Real MLX integration check, no downloaded weights or mocked trainer.

uv run python tests/integration_tiny_qwen.py --output runs/integration-tiny
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten
from mlx_vlm import load
from mlx_vlm.models.qwen3_5 import Model, ModelConfig
from mlx_vlm.utils import save_weights
from PIL import Image
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import (
    PreTrainedTokenizerFast,
    Qwen2VLImageProcessorPil,
    Qwen3VLProcessor,
    Qwen3VLVideoProcessor,
)

TEMPLATE = """{% if tools %}{{ tools | tojson }}\n{% endif %}
{%- for message in messages %}{{ '<|im_start|>' + message['role'] + '\n' }}
{%- if message['content'] is string %}{{ message['content'] }}
{%- else %}{% for block in message['content'] %}
{%- if block['type'] == 'image' %}{{ '<|vision_start|><|image_pad|><|vision_end|>' }}
{%- else %}{{ block['text'] }}{% endif %}{% endfor %}{% endif %}
{%- if message.get('tool_calls') %}{{ message['tool_calls'] | tojson }}{% endif %}
{{- '<|im_end|>\n' }}{% endfor %}
{%- if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"""


def make_checkpoint(root: Path) -> tuple[Path, Path]:
    directory = root / "model"
    directory.mkdir(parents=True)
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    specials = [
        "[UNK]",
        "[PAD]",
        "<|im_start|>",
        "<|im_end|>",
        "<|vision_start|>",
        "<|vision_end|>",
        "<|image_pad|>",
        "<|video_pad|>",
    ]
    vocab = {token: index for index, token in enumerate(alphabet + specials)}
    backend = Tokenizer(models.BPE(vocab=vocab, merges=[], unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="[UNK]",
        pad_token="[PAD]",
        bos_token="<|im_start|>",
        eos_token="<|im_end|>",
        additional_special_tokens=specials[2:],
        model_max_length=4096,
    )
    processor = Qwen3VLProcessor(
        image_processor=Qwen2VLImageProcessorPil(
            patch_size=2,
            temporal_patch_size=2,
            merge_size=2,
            size={"shortest_edge": 64, "longest_edge": 64},
        ),
        video_processor=Qwen3VLVideoProcessor(),
        tokenizer=tokenizer,
        chat_template=TEMPLATE,
    )
    processor.save_pretrained(directory)
    params = {
        "model_type": "qwen3_5",
        "vocab_size": len(vocab),
        "image_token_id": vocab["<|image_pad|>"],
        "video_token_id": vocab["<|video_pad|>"],
        "vision_start_token_id": vocab["<|vision_start|>"],
        "vision_end_token_id": vocab["<|vision_end|>"],
        "eos_token_id": [vocab["<|im_end|>"]],
        "text_config": {
            "model_type": "qwen3_5_text",
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 32,
            "rms_norm_eps": 1e-6,
            "vocab_size": len(vocab),
            "max_position_embeddings": 4096,
            "eos_token_id": vocab["<|im_end|>"],
            "full_attention_interval": 2,
            "linear_num_value_heads": 2,
            "linear_num_key_heads": 2,
            "linear_key_head_dim": 32,
            "linear_value_head_dim": 32,
            "linear_conv_kernel_dim": 4,
            "rope_parameters": {
                "type": "default",
                "mrope_section": [1, 1, 2],
                "rope_theta": 10000,
                "partial_rotary_factor": 0.25,
            },
        },
        "vision_config": {
            "model_type": "qwen3_5",
            "depth": 1,
            "hidden_size": 32,
            "intermediate_size": 64,
            "out_hidden_size": 64,
            "num_heads": 4,
            "in_channels": 3,
            "patch_size": 2,
            "spatial_patch_size": 2,
            "temporal_patch_size": 2,
            "spatial_merge_size": 2,
            "num_position_embeddings": 16,
            "deepstack_visual_indexes": [],
        },
    }
    config = ModelConfig.from_dict(params)
    mx.random.seed(7)
    model = Model(config)
    mx.eval(model.parameters())
    save_weights(directory, model)
    (directory / "config.json").write_text(json.dumps(asdict(config), indent=2))
    Image.new("RGB", (8, 8), (180, 80, 30)).save(root / "image.png")
    rows = [
        {
            "messages": [
                {"role": "user", "content": "Say OK."},
                {"role": "assistant", "content": "OK"},
            ]
        },
        {
            "messages": [
                {
                    "role": "user",
                    "content": [{"type": "image"}, {"type": "text", "text": "Describe the color."}],
                },
                {"role": "assistant", "content": "Orange."},
            ],
            "images": ["image.png"],
        },
    ]
    data = root / "train.jsonl"
    data.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    return directory, data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    model, data = make_checkpoint(root)
    weights = next(model.glob("*.safetensors"))
    base_hash = hashlib.sha256(weights.read_bytes()).hexdigest()
    project = Path(__file__).resolve().parents[1]
    subprocess.run(
        [
            sys.executable,
            str(project / "train.py"),
            "--model",
            str(model),
            "--data",
            str(data),
            "--output",
            str(root / "adapter"),
            "--epochs",
            "1",
            "--lora-rank",
            "2",
            "--lora-alpha",
            "4",
            "--gradient-accumulation-steps",
            "1",
            "--max-seq-length",
            "2048",
            "--no-gradient-checkpointing",
        ],
        check=True,
        cwd=project,
    )
    adapter = mx.load(str(root / "adapter" / "adapters.safetensors"))
    training_result = json.loads((root / "adapter" / "result.json").read_text())
    updates = training_result["metrics"]["optimizer_step"]
    assert updates == 2
    nonzero_updates = sum(
        float(mx.abs(value).sum().item())
        for name, value in adapter.items()
        if name.endswith("lora_b")
    )
    assert nonzero_updates > 0, "No real gradient update reached the adapter"
    assert hashlib.sha256(weights.read_bytes()).hexdigest() == base_hash
    base, _ = load(str(model))
    restored, _ = load(str(model), adapter_path=str(root / "adapter"))
    for (left_name, left), (right_name, right) in zip(
        tree_flatten(base.vision_tower.parameters()),
        tree_flatten(restored.vision_tower.parameters()),
        strict=True,
    ):
        assert left_name == right_name and bool(mx.array_equal(left, right).item())
    subprocess.run(
        [
            sys.executable,
            str(project / "inference.py"),
            "--model",
            str(model),
            "--data",
            str(data),
            "--adapter",
            str(root / "adapter"),
            "--output",
            str(root / "predictions.jsonl"),
            "--max-tokens",
            "8",
            "--context-tokens",
            "4096",
            "--temperature",
            "0",
        ],
        check=True,
        cwd=project,
    )
    records = [json.loads(line) for line in (root / "predictions.jsonl").read_text().splitlines()]
    assert len(records) == 2 and all(row["status"] == "success" for row in records)
    result = {
        "passed": True,
        "architecture": "Qwen3.5 hybrid attention + vision",
        "test_weights": "randomly initialized tiny checkpoint",
        "real_optimizer_updates": updates,
        "nonzero_lora_b_norm": nonzero_updates,
        "base_checkpoint_unchanged": True,
        "vision_frozen": True,
        "adapter_reload": True,
        "text_and_image_inference": True,
    }
    (root / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
