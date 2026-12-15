from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

from jsonschema import ValidationError

from home_agent.agent import Agent, AgentConfig
from home_agent.backends import GenerationConfig, MLXBackend, OpenAIBackend, ReplayBackend
from home_agent.environment import HomeEnvironment
from home_agent.predict import predict_requests, read_requests
from home_agent.queue import TaskQueue
from home_agent.scene import load_scene
from home_agent.sft import SFTConfig, preflight, train_model
from home_agent.sft_data import load_dataset, prepare_dataset


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(
        description="Run a smart-home agent in a local device simulator"
    )
    sub = result.add_subparsers(dest="command", required=True)
    inspect = sub.add_parser("inspect", help="Validate a scene and print its public devices/tools")
    inspect.add_argument("scene", type=Path)
    run = sub.add_parser(
        "run", aliases=["infer"], help="Run inference in the device simulator (or explicit replay)"
    )
    run.add_argument("scene", type=Path, nargs="?", help="Optional executable home scene")
    run.add_argument("--data", type=Path, help="JSONL/JSON message inputs for model inference")
    run.add_argument("--backend", choices=["mlx", "openai", "replay"], default="mlx")
    run.add_argument(
        "--model", help="Local model directory or model ID (required for real inference)"
    )
    run.add_argument("--adapter", help="Optional local MLX LoRA adapter path")
    run.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    run.add_argument("--api-key-env", default="HOME_AGENT_API_KEY")
    run.add_argument("--script", type=Path, help="Human-authored reference script; replay only")
    run.add_argument("--max-decisions", type=int, default=20)
    run.add_argument("--timeout", type=float, default=600)
    run.add_argument("--max-tokens", type=int, default=4096)
    run.add_argument("--context-tokens", type=int, default=65536)
    run.add_argument("--temperature", type=float, default=1.0)
    thinking = run.add_mutually_exclusive_group()
    thinking.add_argument("--no-thinking", dest="thinking", action="store_false", default=None)
    thinking.add_argument("--thinking", dest="thinking", action="store_true")
    run.add_argument("--camera-dark", type=Path, help="Override the example camera's dark image")
    run.add_argument("--camera-lit", type=Path, help="Override the example camera's lit image")
    run.add_argument(
        "--output", type=Path, help="New output JSON file; existing files are preserved"
    )
    sft = sub.add_parser("sft", help="Prepare data and train a language-only LoRA SFT adapter")
    sft_commands = sft.add_subparsers(dest="sft_command", required=True)
    prepare = sft_commands.add_parser(
        "prepare", help="Convert accepted traces to next-decision JSONL"
    )
    prepare.add_argument("--traces", type=Path, required=True)
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--validation-fraction", type=float, default=0.1)
    prepare.add_argument("--seed", type=int, default=42)
    prepare.add_argument(
        "--allow-reference",
        action="store_true",
        help="Include explicitly labeled reference replay data for development",
    )
    validate = sft_commands.add_parser(
        "validate", help="Check JSONL, tool IDs and image references"
    )
    validate.add_argument("data", type=Path)
    train = sft_commands.add_parser("train", help="Run LoRA SFT with the MLX-VLM trainer")
    train.add_argument(
        "--config", type=Path, help="Optional JSON defaults; CLI arguments override it"
    )
    train.add_argument("--model", help="Local base model path or Hugging Face ID")
    train.add_argument("--data", type=Path, help="Training JSONL file or split directory")
    train.add_argument("--output", type=Path, help="Adapter output directory (new directory)")
    for flag in [
        "epochs",
        "batch-size",
        "gradient-accumulation-steps",
        "lora-rank",
        "max-seq-length",
        "seed",
    ]:
        train.add_argument("--" + flag, type=int)
    for flag in ["learning-rate", "lora-alpha", "lora-dropout"]:
        train.add_argument("--" + flag, type=float)
    train.add_argument("--quantization-bits", type=int, choices=[4, 8])
    train.add_argument(
        "--no-gradient-checkpointing",
        dest="gradient_checkpointing",
        action="store_false",
        default=None,
    )
    train_thinking = train.add_mutually_exclusive_group()
    train_thinking.add_argument(
        "--thinking", dest="enable_thinking", action="store_true", default=None
    )
    train_thinking.add_argument("--no-thinking", dest="enable_thinking", action="store_false")
    train.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate data/config and compute steps without loading a model",
    )
    return result


def _training_config(args) -> SFTConfig:
    if args.config:
        config = SFTConfig.from_file(args.config)
    else:
        if not args.model or not args.data:
            raise ValueError("Training requires --model and --data, or --config")
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        config = SFTConfig(
            model=args.model,
            data_directory=args.data.resolve(),
            output_directory=(args.output or Path("adapters") / timestamp).resolve(),
        )
    overrides = {}
    for key in [
        "model",
        "epochs",
        "batch_size",
        "gradient_accumulation_steps",
        "lora_rank",
        "max_seq_length",
        "seed",
        "learning_rate",
        "lora_alpha",
        "lora_dropout",
        "quantization_bits",
        "gradient_checkpointing",
        "enable_thinking",
    ]:
        if getattr(args, key) is not None:
            overrides[key] = getattr(args, key)
    if args.data:
        overrides["data_directory"] = args.data.resolve()
    if args.output:
        overrides["output_directory"] = args.output.resolve()
    model = overrides.get("model", config.model)
    if Path(model).expanduser().exists() or model.startswith(("/", ".", "~")):
        overrides["model"] = str(Path(model).expanduser().resolve())
    return replace(config, **overrides)


def _sft_command(args) -> int:
    if args.sft_command == "prepare":
        result = prepare_dataset(
            args.traces, args.output, args.validation_fraction, args.seed, args.allow_reference
        )
    elif args.sft_command == "validate":
        train, validation = load_dataset(args.data)
        result = {"valid": True, "train_rows": len(train), "validation_rows": len(validation)}
    else:
        config = _training_config(args)
        result = (
            {"dry_run": True, "config": config.to_dict(), "plan": preflight(config)[0]}
            if args.dry_run
            else train_model(config)
        )
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    return 0


def _backend(args, argument_parser):
    adapter_config = {}
    if args.adapter and args.backend == "mlx":
        path = Path(args.adapter)
        metadata = (path if path.is_dir() else path.parent) / "training_config.json"
        if metadata.is_file():
            with metadata.open(encoding="utf-8") as file:
                adapter_config = json.load(file)
            if not args.model:
                args.model = adapter_config.get("model")
    generation = GenerationConfig(
        max_tokens=args.max_tokens,
        max_context_tokens=args.context_tokens,
        temperature=args.temperature,
        enable_thinking=args.thinking
        if args.thinking is not None
        else adapter_config.get("enable_thinking", True),
    )
    if args.backend == "replay":
        if not args.script or args.model or args.adapter:
            argument_parser.error("Replay requires --script and cannot use --model/--adapter")
        return ReplayBackend.from_file(args.script)
    if not args.model or args.script:
        argument_parser.error(
            "Real inference requires --model (or a saved adapter) and no --script"
        )
    if args.backend == "mlx":
        return MLXBackend(args.model, adapter_path=args.adapter, config=generation)
    if args.adapter:
        argument_parser.error("Load adapters on the model server for the openai backend")
    return OpenAIBackend(
        args.base_url, args.model, api_key=os.environ.get(args.api_key_env), config=generation
    )


def main(argv: list[str] | None = None) -> int:
    argument_parser = parser()
    args = argument_parser.parse_args(argv)
    try:
        if args.command == "sft":
            return _sft_command(args)
        if args.command in {"run", "infer"} and args.data:
            if args.scene or args.script or args.backend == "replay":
                argument_parser.error("--data inference cannot be combined with a scene or replay")
            timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            output = args.output or Path("runs") / f"predictions-{timestamp}.jsonl"
            if output.exists():
                argument_parser.error("Output file already exists; choose a new path")
            requests = read_requests(args.data)
            result = predict_requests(
                requests, _backend(args, argument_parser), output, args.timeout
            )
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return int(result["failed"] > 0)
        if not args.scene:
            argument_parser.error("Provide a scene path or --data JSONL")
        scene = load_scene(args.scene)
        if args.command == "inspect":
            environment = HomeEnvironment(scene)
            print(
                json.dumps(
                    {
                        "scene_id": scene.scene_id,
                        "devices": [device.metadata() for device in scene.devices],
                        "tools": environment.registry.schemas(),
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return 0
        if args.output and args.output.exists():
            argument_parser.error("Output file already exists; choose a new path")
        if bool(args.camera_dark) != bool(args.camera_lit):
            argument_parser.error("--camera-dark and --camera-lit must be provided together")
        if args.camera_dark:
            if len(scene.cameras) != 1:
                argument_parser.error("Image overrides require exactly one configured camera")
            for frames in scene.cameras.values():
                frames.update(
                    dark=str(args.camera_dark.resolve()), lit=str(args.camera_lit.resolve())
                )
        config = AgentConfig(args.max_decisions, args.timeout)
        backend = _backend(args, argument_parser)
        queue = TaskQueue()
        queue.submit(scene)
        trace = Agent(backend, config).run_next(queue)
        if trace is None:
            raise ValueError("No task was queued")
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        output = args.output or Path("runs") / f"{timestamp}.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as file:
            json.dump(trace.to_dict(), file, ensure_ascii=False, indent=2)
            file.write("\n")
        print(
            json.dumps(
                {
                    "scene_id": trace.scene_id,
                    "backend": trace.backend,
                    "status": trace.status,
                    "message": trace.final_message,
                    "decisions": trace.decisions,
                    "tool_calls": trace.tool_calls,
                    "checks": trace.checks,
                    "error": trace.error,
                    "trace": str(output.resolve()),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        terminal_ok = trace.status in {"completed", "clarification", "unavailable"}
        return 0 if terminal_ok and trace.checks.get("passed") is not False else 1
    except (RuntimeError, ValidationError, ValueError, OSError, ImportError) as error:
        print(f"home-agent: {error}", file=sys.stderr)
        return 2
