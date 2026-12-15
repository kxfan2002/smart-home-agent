from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import random
from collections import Counter
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from home_agent.sft_data import checked_completion_mask, load_dataset

MLX_VLM_VERSION = "0.8.4"
DEFAULT_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


@dataclass(frozen=True)
class SFTConfig:
    model: str
    data_directory: Path
    output_directory: Path
    epochs: int = 3
    batch_size: int = 1
    gradient_accumulation_steps: int = 16
    learning_rate: float = 2e-4
    lora_rank: int = 32
    lora_alpha: float = 64
    lora_dropout: float = 0.05
    target_modules: list[str] = field(default_factory=lambda: list(DEFAULT_TARGETS))
    max_seq_length: int = 8192
    gradient_checkpointing: bool = True
    enable_thinking: bool = False
    quantization_bits: int | None = None
    quantization_group_size: int = 64
    seed: int = 42
    report_every: int = 10
    save_every: int = 100
    validation_every: int = 100
    preprocess_cache_size: int = 16

    def __post_init__(self):
        values = asdict(self)
        for key in (
            "epochs",
            "batch_size",
            "gradient_accumulation_steps",
            "lora_rank",
            "report_every",
            "save_every",
            "validation_every",
            "preprocess_cache_size",
        ):
            if type(values[key]) is not int or values[key] < 1:
                raise ValueError(f"{key} must be a positive integer")
        if type(self.max_seq_length) is not int or self.max_seq_length < 2:
            raise ValueError("max_seq_length must be at least 2")
        for key in ("learning_rate", "lora_alpha"):
            if isinstance(values[key], bool) or not math.isfinite(values[key]) or values[key] <= 0:
                raise ValueError(f"{key} must be positive and finite")
        if not math.isfinite(self.lora_dropout) or not 0 <= self.lora_dropout < 1:
            raise ValueError("lora_dropout must be in [0, 1)")
        if (
            not isinstance(self.target_modules, list)
            or not self.target_modules
            or not all(isinstance(x, str) and x for x in self.target_modules)
        ):
            raise ValueError("target_modules must be a nonempty string list")
        if len(set(self.target_modules)) != len(self.target_modules):
            raise ValueError("target_modules must be unique")
        if self.quantization_bits not in {None, 4, 8}:
            raise ValueError("quantization_bits must be null, 4 or 8")
        if self.quantization_group_size not in {32, 64, 128}:
            raise ValueError("quantization_group_size must be 32, 64 or 128")
        if not self.model or type(self.enable_thinking) is not bool:
            raise ValueError("A model and a boolean enable_thinking setting are required")
        if type(self.gradient_checkpointing) is not bool:
            raise ValueError("gradient_checkpointing must be a boolean")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("seed must be an integer in [0, 2**32)")

    @classmethod
    def from_file(cls, path: str | Path) -> SFTConfig:
        path = Path(path).resolve()
        with path.open(encoding="utf-8") as file:
            values = json.load(file)
        if not isinstance(values, dict):
            raise ValueError("Training config must be a JSON object")
        for key in ("data_directory", "output_directory"):
            if not isinstance(values.get(key), str):
                raise ValueError(f"Config requires {key}")
            values[key] = (path.parent / Path(values[key]).expanduser()).resolve()
        model = values.get("model")
        if not isinstance(model, str) or not model:
            raise ValueError("Config requires a model path or Hugging Face ID")
        if model.startswith((".", "/", "~")):
            values["model"] = str((path.parent / Path(model).expanduser()).resolve())
        try:
            return cls(**values)
        except TypeError as error:
            raise ValueError(f"Invalid training config: {error}") from error

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result.update(
            data_directory=str(self.data_directory), output_directory=str(self.output_directory)
        )
        return result


def training_plan(config: SFTConfig, train: list[dict], validation: list[dict]) -> dict[str, Any]:
    def batches(rows):
        counts = Counter("image" if row.get("images") else "text" for row in rows)
        if any(count % config.batch_size for count in counts.values()):
            raise ValueError(
                "Each media group must be divisible by batch_size; use batch_size=1 "
                "to preserve every example"
            )
        return sum(count // config.batch_size for count in counts.values())

    train_batches = batches(train)
    batches(validation)
    if not train_batches:
        raise ValueError("No training batches")
    microsteps = train_batches * config.epochs
    return {
        "algorithm": "sft",
        "adaptation": "lora",
        "supervision": "last_assistant_only",
        "train_rows": len(train),
        "validation_rows": len(validation),
        "batches_per_epoch": train_batches,
        "microsteps": microsteps,
        "optimizer_updates": math.ceil(microsteps / config.gradient_accumulation_steps),
        "nominal_effective_batch_size": config.batch_size * config.gradient_accumulation_steps,
        "mlx_vlm_version": MLX_VLM_VERSION,
        "checks_requiring_model": [
            "tokenized lengths",
            "native template prefix alignment",
            "completion masks",
            "matched LoRA modules",
            "frozen vision",
        ],
    }


def preflight(config: SFTConfig) -> tuple[dict, list[dict], list[dict]]:
    if config.output_directory.exists():
        raise FileExistsError("Use a new adapter output directory")
    train, validation = load_dataset(config.data_directory)
    plan = training_plan(config, train, validation)
    files = (
        [config.data_directory]
        if config.data_directory.is_file()
        else [config.data_directory / name for name in ("train.jsonl", "validation.jsonl")]
    )
    plan["dataset_sha256"] = {
        str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in files if path.is_file()
    }
    return plan, train, validation


def _require_training_dependencies() -> None:
    try:
        version = importlib.metadata.version("mlx-vlm")
    except importlib.metadata.PackageNotFoundError as error:
        raise RuntimeError(
            "Install SFT dependencies with: uv sync --extra train --extra dev"
        ) from error
    if version != MLX_VLM_VERSION:
        raise RuntimeError(f"This SFT adapter targets mlx-vlm=={MLX_VLM_VERSION}; found {version}")


def _dataset(rows, model, processor, config):
    import mlx.core as mx
    from mlx_vlm.trainer.vlm.cross_entropy.dataset import VisionDataset

    class NativeTemplateDataset(VisionDataset):
        def _render(self, conversation, add_generation_prompt, images, audio, kwargs):
            # Exactly the native template used by the inference backend; no message reconstruction.
            return processor.apply_chat_template(
                conversation, tokenize=False, add_generation_prompt=add_generation_prompt, **kwargs
            )

        def _prepare(self, *args, **kwargs):
            inputs = super()._prepare(*args, **kwargs)
            self.prepared_calls.append(inputs)
            return inputs

        def process(self, row):
            self.prepared_calls = []
            inputs = super().process(row)
            if len(self.prepared_calls) != 2:
                raise ValueError("Expected one full conversation and one assistant prefix")
            full, prefix = self.prepared_calls
            prefix_ids = [
                token
                for token, active in zip(
                    prefix["input_ids"].tolist(), prefix["attention_mask"].tolist(), strict=True
                )
                if active
            ]
            mask = checked_completion_mask(
                full["input_ids"].tolist(), prefix_ids, full["attention_mask"].tolist()
            )
            inputs["completion_mask"] = mx.array(mask, dtype=mx.int32)
            self.prepared_calls = []
            return inputs

    native = NativeTemplateDataset(
        rows,
        model.config,
        processor,
        config=SimpleNamespace(
            train_on_completions=True,
            chat_template_kwargs={"enable_thinking": config.enable_thinking},
        ),
    )

    class CheckedDataset:
        def __init__(self):
            self.config = native.config
            self._get = lru_cache(maxsize=config.preprocess_cache_size)(self._process)

        def __len__(self):
            return len(rows)

        def __getitem__(self, index):
            return self._get(index)

        def _process(self, index):
            result = native[index]
            length = result["input_ids"].shape[-1]
            if length > config.max_seq_length:
                label = rows[index].get("id", str(index))
                raise ValueError(
                    f"SFT example {label} has {length} tokens, exceeding "
                    f"max_seq_length={config.max_seq_length}; increase the limit "
                    "or shorten the example explicitly"
                )
            return result

        def itemlen(self, index):
            return self[index]["input_ids"].shape[-1]

        def media_signature(self, index):
            return native.media_signature(index)

    dataset = CheckedDataset()
    # Fail before the first optimizer update if a row has lost images, targets or alignment.
    for index in range(len(dataset)):
        dataset[index]
    return dataset


def _adapter_report(model, flatten, targets):
    trainable = dict(flatten(model.trainable_parameters()))
    if not trainable or any(
        not name.startswith("language_model.") or not name.endswith((".lora_a", ".lora_b"))
        for name in trainable
    ):
        raise ValueError(
            "Only language-model LoRA parameters may be trainable; check frozen vision"
        )
    modules = sorted({name.rsplit(".", 1)[0] for name in trainable})
    missing = [
        target
        for target in targets
        if not any(name == target or name.endswith("." + target) for name in modules)
    ]
    if missing:
        raise ValueError(f"Requested LoRA modules did not match the model: {missing}")
    return {
        "matched_modules": modules,
        "trainable_parameters": sum(value.size for value in trainable.values()),
        "base_quantization": getattr(model, "_vlm_adapter_config", {}).get("base_quantization", {}),
    }


def train_model(config: SFTConfig) -> dict[str, Any]:
    plan, train, validation = preflight(config)
    _require_training_dependencies()
    import mlx.core as mx
    import mlx.optimizers as optim
    import numpy as np
    from mlx.utils import tree_flatten
    from mlx_vlm import load
    from mlx_vlm.trainer import Trainer, VLMTrainingArgs, prepare_model_for_training

    random.seed(config.seed)
    np.random.seed(config.seed)
    mx.random.seed(config.seed)
    config.output_directory.mkdir(parents=True, exist_ok=False)

    def save_json(name, value):
        (config.output_directory / name).write_text(
            json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8"
        )

    save_json("training_config.json", config.to_dict())

    class Callback:
        def _write(self, kind, metrics):
            with (config.output_directory / "progress.jsonl").open("a", encoding="utf-8") as file:
                file.write(json.dumps({"kind": kind, **metrics}, default=str) + "\n")

        def on_train_loss_report(self, metrics):
            self._write("train", metrics)

        def on_val_loss_report(self, metrics):
            self._write("validation", metrics)

    try:
        model, processor = load(config.model)
        model = prepare_model_for_training(
            model,
            train_type="lora",
            lora_rank=config.lora_rank,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            target_modules=config.target_modules,
            quantization_bits=config.quantization_bits,
            quantization_group_size=config.quantization_group_size,
            verbose=False,
        )
        plan.update(_adapter_report(model, tree_flatten, config.target_modules))
        save_json("training_plan.json", plan)
        train_data = _dataset(train, model, processor, config)
        validation_data = _dataset(validation, model, processor, config) if validation else None
        args = VLMTrainingArgs(
            batch_size=config.batch_size,
            iters=plan["microsteps"],
            gradient_accumulation_steps=config.gradient_accumulation_steps,
            max_seq_length=config.max_seq_length,
            train_on_completions=True,
            grad_checkpoint=config.gradient_checkpointing,
            steps_per_report=config.report_every,
            steps_per_eval=config.validation_every if validation else None,
            steps_per_save=config.save_every,
            val_batches=-1,
            adapter_file=str(config.output_directory / "adapters.safetensors"),
        )
        trainer = Trainer(
            model,
            args,
            algorithm="sft",
            prepared=True,
            optimizer=optim.AdamW(learning_rate=config.learning_rate, weight_decay=0.0),
            train_dataset=train_data,
            eval_dataset=validation_data,
            processing_class=processor,
            seed=config.seed,
            training_callback=Callback(),
        )
        metrics = trainer.train()
        trainer.save_adapter()
        save_json("metrics.json", metrics)
        result = {
            "status": "completed",
            "adapter_directory": str(config.output_directory),
            "model": config.model,
            "algorithm": "sft",
            "plan": plan,
            "metrics": metrics,
        }
        save_json("result.json", result)
        return result
    except Exception as error:
        save_json("result.json", {"status": "failed", "error": str(error)})
        raise
