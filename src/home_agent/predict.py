from __future__ import annotations

import copy
import json
import time
from pathlib import Path
from typing import Any

from home_agent.agent import Backend


def read_requests(path: Path) -> list[dict[str, Any]]:
    path = path.resolve()
    with path.open(encoding="utf-8") as file:
        if path.suffix.lower() == ".json":
            data = json.load(file)
            rows = data if isinstance(data, list) else [data]
        else:
            rows = [json.loads(line) for line in file if line.strip()]
    requests = []
    for index, original in enumerate(rows):
        if not isinstance(original, dict):
            raise ValueError(f"Input row {index + 1} must be an object")
        row = copy.deepcopy(original)
        messages = row.get("messages")
        if messages is None and isinstance(row.get("prompt"), str):
            messages = [{"role": "user", "content": row["prompt"]}]
        if not isinstance(messages, list) or not messages:
            raise ValueError(f"Input row {index + 1} requires messages or a text prompt")
        reference = None
        if messages[-1].get("role") == "assistant":
            reference = messages.pop()  # Training targets are never sent back to the model.
        if not messages:
            raise ValueError("A prediction needs context before its optional reference answer")
        images = iter(row.get("images", []))
        for message in messages:
            if message.get("role") not in {"system", "user", "assistant", "tool"}:
                raise ValueError(f"Invalid role in input row {index + 1}")
            if message.get("image_paths"):
                message["image_paths"] = [
                    str((path.parent / p).resolve()) for p in message["image_paths"]
                ]
                for image_path in message["image_paths"]:
                    if not Path(image_path).is_file():
                        raise FileNotFoundError(image_path)
            if isinstance(message.get("content"), list):
                for block in message["content"]:
                    if block.get("type") == "image":
                        listed_image = next(images, None)
                        image = block.get("image") or listed_image
                        if not isinstance(image, str):
                            raise ValueError("Each image placeholder requires a local image path")
                        resolved = (path.parent / image).resolve()
                        if listed_image and (path.parent / listed_image).resolve() != resolved:
                            raise ValueError(
                                "Image block and images list reference different files"
                            )
                        if not resolved.is_file():
                            raise FileNotFoundError(resolved)
                        block["image"] = str(resolved)
        if next(images, None) is not None:
            raise ValueError("Input has more images than image placeholders")
        tools = row.get("tools", [])
        if not isinstance(tools, list):
            raise ValueError("tools must be a list")
        requests.append(
            {
                "id": row.get("id", index),
                "messages": messages,
                "tools": tools,
                "reference": reference,
            }
        )
    if not requests:
        raise ValueError("Input file contains no requests")
    return requests


def predict_requests(
    requests: list[dict[str, Any]], backend: Backend, output: Path, timeout_seconds: float = 600
) -> dict[str, Any]:
    if timeout_seconds <= 0:
        raise ValueError("timeout must be positive")
    output.parent.mkdir(parents=True, exist_ok=True)
    failed = 0
    with output.open("x", encoding="utf-8") as file:
        for request in requests:
            record = {"id": request["id"], "backend": backend.name}
            start = time.monotonic()
            try:
                generate = getattr(backend, "generate", backend.decide)
                decision = generate(request["messages"], request["tools"], start + timeout_seconds)
                if time.monotonic() - start >= timeout_seconds:
                    raise TimeoutError("Inference request exceeded its deadline")
                record.update(
                    status="success", assistant=decision.to_message(), usage=decision.usage
                )
            except (RuntimeError, ValueError, OSError) as error:
                failed += 1
                record.update(status="error", error=str(error))
            if request["reference"] is not None:
                record["reference"] = request["reference"]
            record["elapsed_seconds"] = time.monotonic() - start
            file.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            file.flush()
    return {
        "requests": len(requests),
        "succeeded": len(requests) - failed,
        "failed": failed,
        "output": str(output.resolve()),
    }
