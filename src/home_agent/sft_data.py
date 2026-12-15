from __future__ import annotations

import copy
import hashlib
import io
import json
import random
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator, SchemaError, ValidationError
from PIL import Image

from home_agent.backends import prepare_messages
from home_agent.parsing import parse_openai_message


def validate_row(row: dict[str, Any], base_path: Path) -> dict[str, Any]:
    """One last-assistant target with only its preceding observations as context."""
    if not isinstance(row, dict):
        raise ValueError("Each SFT row must be a JSON object")
    json.dumps(row, allow_nan=False)
    result = copy.deepcopy(row)
    if "messages" not in result and "prompt" in result and "completion" in result:
        result["messages"] = [
            {"role": "user", "content": result["prompt"]},
            {"role": "assistant", "content": result["completion"]},
        ]
    messages, tools = result.get("messages"), result.setdefault("tools", [])
    if not isinstance(messages, list) or len(messages) < 2:
        raise ValueError("SFT rows require a messages list with context and a target")
    if not isinstance(tools, list):
        raise ValueError("tools must be a list; tool-calling examples must include their schemas")
    definitions = {}
    for definition in tools:
        if not isinstance(definition, dict) or not isinstance(definition.get("function"), dict):
            raise ValueError("Tool definitions must contain a function object")
        function = definition.get("function", {})
        name = function.get("name")
        if (
            not isinstance(name, str)
            or not name
            or name in definitions
            or not isinstance(function.get("parameters"), dict)
        ):
            raise ValueError("Tools require unique names and parameter schemas")
        Draft202012Validator.check_schema(function["parameters"])
        definitions[name] = function["parameters"]
    pending: set[str] = set()
    seen_calls: set[str] = set()
    image_count = 0
    for message in messages:
        if not isinstance(message, dict):
            raise ValueError("Messages must be objects")
        role = message.get("role")
        if role not in {"system", "user", "assistant", "tool"}:
            raise ValueError(f"Unsupported role: {role}")
        if "image_paths" in message:
            raise ValueError("Convert raw trace image_paths with 'sft prepare' first")
        content = message.setdefault("content", "")
        if not isinstance(content, (str, list)):
            raise ValueError("Message content must be text or a content block list")
        if isinstance(content, list):
            for block in content:
                if not isinstance(block, dict) or block.get("type") not in {"text", "image"}:
                    raise ValueError("Use text/image blocks and the row's ordered images list")
                if block["type"] == "image":
                    if role != "user":
                        raise ValueError("Camera evidence must be a user observation")
                    image_count += 1
        if role == "assistant":
            if pending:
                raise ValueError("Assistant decision appears before all tool results")
            for call in message.get("tool_calls", []):
                call_id = call.get("id")
                if not call_id or call_id in seen_calls:
                    raise ValueError("Tool calls need unique nonempty IDs")
                seen_calls.add(call_id)
                pending.add(call_id)
        elif role == "tool":
            call_id = message.get("tool_call_id")
            if call_id not in pending:
                raise ValueError("Tool result has no matching pending call")
            pending.remove(call_id)
    if messages[0]["role"] == "assistant" or messages[-1]["role"] != "assistant":
        raise ValueError("Each SFT row needs context and must end at one assistant target")
    target = parse_openai_message(messages[-1], tools)
    for call in target.tool_calls:
        if call.name not in definitions:
            raise ValueError(f"Training target uses unknown tool: {call.name}")
        Draft202012Validator(definitions[call.name]).validate(call.arguments)
    paths = result.get("images", [])
    if not isinstance(paths, list) or len(paths) != image_count:
        raise ValueError("Image placeholders and the ordered images list must match")
    resolved = []
    for raw_path in paths:
        if not isinstance(raw_path, str):
            raise ValueError("Image paths must be strings")
        path = (base_path / raw_path).resolve()
        with Image.open(path) as image:
            image.verify()
        resolved.append(str(path))
    result["images"] = resolved
    return result


def load_split(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as file:
        for number, line in enumerate(file, 1):
            if line.strip():
                try:
                    row = validate_row(json.loads(line), path.parent)
                    if row.get("supervision") == "last_assistant_only":
                        rows.append(row)
                    else:
                        # Supervise every assistant turn using only its preceding evidence.
                        identity = (
                            row.get("scene_id")
                            or hashlib.sha256(
                                json.dumps(row["messages"], sort_keys=True).encode()
                            ).hexdigest()
                        )
                        for index, message in enumerate(row["messages"]):
                            if message["role"] != "assistant":
                                continue
                            prefix = copy.deepcopy(row)
                            prefix["messages"] = row["messages"][: index + 1]
                            image_count = sum(
                                block.get("type") == "image"
                                for msg in prefix["messages"]
                                if isinstance(msg.get("content"), list)
                                for block in msg["content"]
                            )
                            prefix.update(
                                images=row["images"][:image_count],
                                scene_id=identity,
                                id=f"{row.get('id', number)}:turn-{index}",
                                supervision="last_assistant_only",
                            )
                            rows.append(validate_row(prefix, path.parent))
                except (ValueError, OSError, ValidationError, SchemaError) as error:
                    raise ValueError(f"{path.name}:{number}: {error}") from error
    return rows


def load_dataset(directory: str | Path) -> tuple[list[dict], list[dict]]:
    directory = Path(directory).resolve()
    train = load_split(directory if directory.is_file() else directory / "train.jsonl")
    validation_path = directory / "validation.jsonl"
    validation = (
        load_split(validation_path) if directory.is_dir() and validation_path.exists() else []
    )
    if not train:
        raise ValueError("train.jsonl contains no training rows")
    train_ids = {row.get("scene_id") for row in train} - {None}
    validation_ids = {row.get("scene_id") for row in validation} - {None}
    if train_ids & validation_ids:
        raise ValueError("Scenes overlap between train and validation")
    return train, validation


def _save_image(image: Image.Image, directory: Path) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    payload = buffer.getvalue()
    relative = Path("images") / (hashlib.sha256(payload).hexdigest() + ".png")
    path = directory / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_bytes(payload)
    return relative.as_posix()


def trace_rows(
    trace: dict[str, Any], trace_path: Path, destination: Path, image_max_side: int = 768
) -> list[dict[str, Any]]:
    """Expand a trajectory into decision prefixes without including future results."""
    if not trace.get("tools"):
        raise ValueError("Trace has no tools; regenerate it with the current inference runner")
    rows = []
    messages = copy.deepcopy(trace["messages"])
    for message in messages:
        if message.get("image_paths"):
            message["image_paths"] = [
                str((trace_path.parent / path).resolve()) for path in message["image_paths"]
            ]
    source_hash = hashlib.sha256(trace_path.read_bytes()).hexdigest()
    for index, message in enumerate(messages):
        if message.get("role") != "assistant":
            continue
        prepared, images = prepare_messages(messages[: index + 1], "hf", image_max_side)
        paths = [_save_image(image, destination) for image in images]
        row = {
            "id": f"{source_hash[:16]}:{index}",
            "scene_id": trace["scene_id"],
            "source_backend": trace["backend"],
            "messages": prepared,
            "tools": copy.deepcopy(trace["tools"]),
            "images": paths,
            "supervision": "last_assistant_only",
        }
        validate_row(row, destination)
        rows.append(row)
    if not rows:
        raise ValueError("Trace contains no assistant decisions")
    return rows


def prepare_dataset(
    trace_directory: Path,
    output_directory: Path,
    validation_fraction: float = 0.1,
    seed: int = 42,
    allow_reference: bool = False,
) -> dict[str, Any]:
    if not 0 <= validation_fraction < 1:
        raise ValueError("validation_fraction must be in [0, 1)")
    if output_directory.exists():
        raise FileExistsError("Choose a new dataset output directory")
    paths = sorted(trace_directory.glob("*.json"))
    if not paths:
        raise ValueError("No JSON traces found")
    accepted, rejected = [], []
    for path in paths:
        with path.open(encoding="utf-8") as file:
            trace = json.load(file)
        reason = None
        if not isinstance(trace, dict) or not {"scene_id", "backend", "messages"} <= trace.keys():
            reason = "not_an_agent_trace"
        elif trace["backend"] == "reference_replay" and not allow_reference:
            reason = "reference_replay"
        elif trace.get("status") not in {"completed", "clarification", "unavailable"}:
            reason = "unsuccessful_termination"
        elif trace.get("checks", {}).get("passed") is not True:
            reason = "structural_checks_not_passed"
        if reason:
            rejected.append({"file": path.name, "reason": reason})
        else:
            accepted.append((path, trace))
    if not accepted:
        counts = dict(Counter(row["reason"] for row in rejected))
        raise ValueError(f"No accepted traces. Rejections: {counts}")
    scene_ids = sorted({trace["scene_id"] for _, trace in accepted})
    random.Random(seed).shuffle(scene_ids)
    validation_count = 0
    if validation_fraction and len(scene_ids) > 1:
        validation_count = max(
            1, min(len(scene_ids) - 1, round(len(scene_ids) * validation_fraction))
        )
    validation_scenes = set(scene_ids[:validation_count])
    output_directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".sft-", dir=output_directory.parent) as temporary:
        destination = Path(temporary) / "dataset"
        destination.mkdir()
        splits: dict[str, list[dict[str, Any]]] = {"train": [], "validation": []}
        sources = []
        for path, trace in accepted:
            split = "validation" if trace["scene_id"] in validation_scenes else "train"
            splits[split].extend(trace_rows(trace, path, destination))
            sources.append(
                {
                    "file": path.name,
                    "scene_id": trace["scene_id"],
                    "backend": trace["backend"],
                    "split": split,
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }
            )
        for split, rows in splits.items():
            with (destination / f"{split}.jsonl").open("w", encoding="utf-8") as file:
                for row in rows:
                    file.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        manifest = {
            "format": "home-agent-next-decision-sft-v1",
            "seed": seed,
            "supervision": "last_assistant_only",
            "split_unit": "scene_id",
            "train_rows": len(splits["train"]),
            "validation_rows": len(splits["validation"]),
            "accepted_traces": len(accepted),
            "rejected": rejected,
            "sources": sources,
            "acceptance_scope": "structural checks only; visual semantics need independent review",
            "contains_reference_replay": any(
                t["backend"] == "reference_replay" for _, t in accepted
            ),
        }
        (destination / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        destination.rename(output_directory)
    return manifest


def checked_completion_mask(
    input_ids: list[int], prefix_ids: list[int], attention_mask: list[int]
) -> list[int]:
    """Reject token boundary mismatches rather than silently shifting the target."""
    if len(input_ids) != len(attention_mask) or any(v not in (0, 1) for v in attention_mask):
        raise ValueError("Attention mask must be binary and aligned with input IDs")
    active_ids = [token for token, active in zip(input_ids, attention_mask, strict=True) if active]
    if not prefix_ids or active_ids[: len(prefix_ids)] != prefix_ids:
        raise ValueError("Native chat template is not token-prefix-stable for this SFT example")
    if len(active_ids) <= len(prefix_ids):
        raise ValueError("Assistant target has no supervised tokens")
    mask, seen = [], 0
    for active in attention_mask:
        mask.append(int(bool(active) and seen >= len(prefix_ids)))
        seen += bool(active)
    return mask
