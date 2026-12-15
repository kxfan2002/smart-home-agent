from __future__ import annotations

import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from home_agent.agent import Agent
from home_agent.backends import ReplayBackend
from home_agent.cli import main
from home_agent.environment import HomeEnvironment
from home_agent.scene import load_scene
from home_agent.sft import SFTConfig, _adapter_report, _dataset, preflight, train_model
from home_agent.sft_data import trace_rows
from home_agent.types import Decision, ToolCall

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def config_with_data(tmp_path):
    scene = load_scene(EXAMPLES / "movie.json")
    replay = ReplayBackend.from_file(EXAMPLES / "reference" / "movie.json")
    trace = Agent(replay).run(HomeEnvironment(scene)).to_dict()
    path = tmp_path / "trace.json"
    path.write_text(json.dumps(trace))
    rows = trace_rows(trace, path, tmp_path)
    data = tmp_path / "data"
    data.mkdir()
    (data / "train.jsonl").write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    config = SFTConfig(
        model="test/base",
        data_directory=data,
        output_directory=tmp_path / "adapter",
        target_modules=["q_proj"],
        epochs=1,
        gradient_accumulation_steps=2,
    )
    return config


def test_dry_run_validates_steps_without_loading_or_importing_a_model(
    tmp_path, monkeypatch, capsys
):
    config = config_with_data(tmp_path)
    config_path = tmp_path / "sft.json"
    config_path.write_text(json.dumps(config.to_dict()))

    def forbidden():
        raise AssertionError("A dry run must not require a model backend")

    monkeypatch.setattr("home_agent.sft._require_training_dependencies", forbidden)
    assert main(["sft", "train", "--config", str(config_path), "--dry-run"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["plan"]["train_rows"] == 6
    assert result["plan"]["microsteps"] == 6
    assert result["plan"]["optimizer_updates"] == 3
    assert result["plan"]["algorithm"] == "sft"
    assert not config.output_directory.exists()


def test_mixed_media_incomplete_batches_are_not_silently_dropped(tmp_path):
    config = config_with_data(tmp_path)
    values = config.to_dict()
    values["batch_size"] = 4
    values["data_directory"] = Path(values["data_directory"])
    values["output_directory"] = Path(values["output_directory"])
    with pytest.raises(ValueError, match="preserve every example"):
        preflight(SFTConfig(**values))


def test_training_contract_saves_an_adapter_and_uses_sft_only(tmp_path, monkeypatch):
    config = config_with_data(tmp_path)
    observed = {}
    core, optim, utils = (
        ModuleType("mlx.core"),
        ModuleType("mlx.optimizers"),
        ModuleType("mlx.utils"),
    )
    core.random = SimpleNamespace(seed=lambda seed: observed.update(seed=seed))
    optim.AdamW = lambda **kwargs: ("adamw", kwargs)
    utils.tree_flatten = lambda values: list(values.items())
    model = SimpleNamespace(
        trainable_parameters=lambda: {
            "language_model.layers.0.q_proj.lora_a": SimpleNamespace(size=4),
            "language_model.layers.0.q_proj.lora_b": SimpleNamespace(size=4),
        },
        _vlm_adapter_config={},
    )
    vlm, trainer_module = ModuleType("mlx_vlm"), ModuleType("mlx_vlm.trainer")
    vlm.load = lambda name: (model, object())

    def prepare(value, **kwargs):
        observed["prepare"] = kwargs
        return value

    class Trainer:
        def __init__(self, value, args, **kwargs):
            observed.update(args=args, trainer_kwargs=kwargs)
            self.args, self.callback = args, kwargs["training_callback"]

        def train(self):
            self.callback.on_train_loss_report({"loss": 1.0})
            return {"loss": 1.0}

        def save_adapter(self):
            # A stub artifact for contract tests, not a real safetensors checkpoint.
            Path(self.args.adapter_file).write_bytes(b"test adapter")
            (config.output_directory / "adapter_config.json").write_text("{}")

    trainer_module.Trainer = Trainer
    trainer_module.VLMTrainingArgs = lambda **kwargs: SimpleNamespace(**kwargs)
    trainer_module.prepare_model_for_training = prepare
    numpy = ModuleType("numpy")
    numpy.random = SimpleNamespace(seed=lambda seed: None)
    modules = {
        "mlx": ModuleType("mlx"),
        "mlx.core": core,
        "mlx.optimizers": optim,
        "mlx.utils": utils,
        "mlx_vlm": vlm,
        "mlx_vlm.trainer": trainer_module,
        "numpy": numpy,
    }
    for name, value in modules.items():
        monkeypatch.setitem(sys.modules, name, value)
    monkeypatch.setattr("home_agent.sft._require_training_dependencies", lambda: None)
    monkeypatch.setattr("home_agent.sft._dataset", lambda rows, *args: rows)
    result = train_model(config)
    assert result["status"] == "completed"
    assert observed["trainer_kwargs"]["algorithm"] == "sft"
    assert observed["trainer_kwargs"]["prepared"] is True
    assert observed["args"].train_on_completions is True
    assert observed["args"].iters == 6
    assert observed["prepare"]["train_type"] == "lora"
    assert observed["prepare"]["quantization_bits"] is None
    assert (config.output_directory / "adapters.safetensors").is_file()
    assert (config.output_directory / "progress.jsonl").is_file()
    assert (
        json.loads((config.output_directory / "training_config.json").read_text())["model"]
        == config.model
    )


def test_training_rejects_unfrozen_vision_parameters():
    model = SimpleNamespace(
        trainable_parameters=lambda: {"vision_tower.weight": SimpleNamespace(size=4)}
    )
    with pytest.raises(ValueError, match="frozen vision"):
        _adapter_report(model, lambda values: list(values.items()), ["q_proj"])


def test_inference_reads_base_model_and_template_setting_from_training_artifact(
    tmp_path, monkeypatch, capsys
):
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "training_config.json").write_text(
        json.dumps({"model": "test/trained-base", "enable_thinking": False})
    )
    observed = {}

    class Backend:
        name = "test_adapter_inference"

        def __init__(self, model, adapter_path, config):
            observed.update(model=model, adapter=adapter_path, thinking=config.enable_thinking)

        def decide(self, messages, tools, deadline):
            return Decision(
                tool_calls=(
                    ToolCall(
                        "finish_task",
                        {"status": "unavailable", "message": "No garage door is registered."},
                    ),
                )
            )

    monkeypatch.setattr("home_agent.cli.MLXBackend", Backend)
    assert (
        main(
            [
                "infer",
                str(EXAMPLES / "unavailable.json"),
                "--adapter",
                str(adapter),
                "--output",
                str(tmp_path / "trace.json"),
            ]
        )
        == 0
    )
    assert observed == {"model": "test/trained-base", "adapter": str(adapter), "thinking": False}
    assert json.loads(capsys.readouterr().out)["status"] == "unavailable"


@pytest.mark.parametrize("bad_prefix,max_length", [(False, 10), (True, 10), (False, 3)])
def test_prepared_dataset_checks_native_prefix_and_refuses_truncation(
    tmp_path, monkeypatch, bad_prefix, max_length
):
    observed = {}

    class Array:
        def __init__(self, values):
            self.values, self.shape = values, (len(values),)

        def tolist(self):
            return self.values

    class VisionDataset:
        def __init__(self, rows, model_config, processor, config):
            self.rows, self.config = rows, model_config
            self.kwargs = config.chat_template_kwargs

        def __getitem__(self, index):
            return self.process(self.rows[index])

        def media_signature(self, index):
            return ()

        def process(self, row):
            full = self._prepare(self._render(row["messages"], False, [], [], self.kwargs))
            self._prepare(self._render(row["messages"][:-1], True, [], [], self.kwargs))
            return full

        def _prepare(self, prompt):
            values = [10, 20, 30, 40] if prompt == "full" else [10, 20, 99 if bad_prefix else 30]
            return {"input_ids": Array(values), "attention_mask": Array([1] * len(values))}

    core = ModuleType("mlx.core")
    core.array, core.int32 = lambda values, dtype: Array(values), "int32"
    module = ModuleType("mlx_vlm.trainer.vlm.cross_entropy.dataset")
    module.VisionDataset = VisionDataset
    monkeypatch.setitem(sys.modules, "mlx", ModuleType("mlx"))
    monkeypatch.setitem(sys.modules, "mlx.core", core)
    monkeypatch.setitem(sys.modules, "mlx_vlm.trainer.vlm.cross_entropy.dataset", module)

    def template(messages, **kwargs):
        observed.update(kwargs)
        return "prefix" if kwargs["add_generation_prompt"] else "full"

    processor = SimpleNamespace(apply_chat_template=template)
    model = SimpleNamespace(config={"model_type": "qwen3_5"})
    config = SFTConfig("test/base", tmp_path, tmp_path / "adapter", max_seq_length=max_length)
    rows = [
        {
            "messages": [
                {"role": "user", "content": "task"},
                {"role": "assistant", "content": "answer"},
            ]
        }
    ]
    if bad_prefix or max_length < 4:
        with pytest.raises(ValueError):
            _dataset(rows, model, processor, config)
    else:
        dataset = _dataset(rows, model, processor, config)
        assert dataset[0]["completion_mask"].tolist() == [0, 0, 0, 1]
        assert observed["enable_thinking"] is False
        assert observed["tokenize"] is False
