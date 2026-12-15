from __future__ import annotations

import base64
import copy
import io
import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

from home_agent.agent import BackendError
from home_agent.parsing import ParseError, parse_model_text, parse_openai_message
from home_agent.types import Decision


@dataclass(frozen=True)
class GenerationConfig:
    max_tokens: int = 4096
    temperature: float = 1.0
    top_p: float = 0.95
    top_k: int = 20
    min_p: float = 0.0
    presence_penalty: float = 1.5
    repetition_penalty: float = 1.0
    enable_thinking: bool = True
    max_context_tokens: int = 65536
    image_max_side: int = 768

    def __post_init__(self):
        if self.max_tokens < 1 or self.max_context_tokens <= self.max_tokens:
            raise ValueError("Context size must be greater than the positive output token limit")
        if self.temperature < 0 or not 0 < self.top_p <= 1 or self.top_k < 0:
            raise ValueError("Invalid sampling settings")
        if not 0 <= self.min_p <= 1 or self.image_max_side < 1:
            raise ValueError("Invalid min_p or image size")


def prepare_messages(
    messages: list[dict[str, Any]], mode: str, image_max_side: int = 768
) -> tuple[list[dict[str, Any]], list[Image.Image]]:
    """Keep tool results intact and attach real pixels in the following observation turn."""
    if mode not in {"hf", "openai"}:
        raise ValueError(f"Unknown message format: {mode}")
    result: list[dict[str, Any]] = []
    images: list[Image.Image] = []

    def image_block(path):
        try:
            with Image.open(path) as source:
                picture = ImageOps.exif_transpose(source).convert("RGB")
                picture.thumbnail((image_max_side, image_max_side), Image.Resampling.LANCZOS)
        except (OSError, ValueError) as error:
            raise BackendError(f"Cannot load observation image: {path}") from error
        images.append(picture)
        if mode == "hf":
            return {"type": "image"}
        buffer = io.BytesIO()
        picture.save(buffer, format="JPEG")
        uri = "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()
        return {"type": "image_url", "image_url": {"url": uri}}

    for original in messages:
        row = copy.deepcopy(original)
        paths = row.pop("image_paths", [])
        for call in row.get("tool_calls", []):
            function = call["function"]
            arguments = function["arguments"]
            if mode == "hf" and isinstance(arguments, str):
                function["arguments"] = json.loads(arguments)
            elif mode == "openai" and isinstance(arguments, dict):
                function["arguments"] = json.dumps(arguments, ensure_ascii=False)
        if isinstance(row.get("content"), list):
            blocks = []
            for block in row["content"]:
                if block.get("type") == "image":
                    if not block.get("image"):
                        raise BackendError("An image observation is missing its local image path")
                    blocks.append(image_block(block["image"]))
                else:
                    blocks.append(block)
            row["content"] = blocks
        result.append(row)
        if not paths:
            continue
        if row["role"] != "tool":
            raise BackendError("Images must originate from a camera tool result")
        content: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": f"Camera observation returned by tool call {row['tool_call_id']}. "
                "The attached images are the tool's visual evidence.",
            }
        ]
        for path in paths:
            content.append(image_block(path))
        result.append({"role": "user", "content": content})
    return result, images


class ReplayBackend:
    """Human-authored reference decisions for infrastructure checks, never model inference."""

    name = "reference_replay"

    def __init__(self, decisions: list[dict[str, Any]]):
        self._decisions = iter(copy.deepcopy(decisions))

    @classmethod
    def from_file(cls, path: str | Path) -> ReplayBackend:
        with Path(path).open(encoding="utf-8") as file:
            data = json.load(file)
        if not isinstance(data, list):
            raise ValueError("Reference script must be a JSON list of assistant messages")
        return cls(data)

    def decide(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], deadline: float
    ) -> Decision:
        try:
            return parse_openai_message(next(self._decisions), tools)
        except StopIteration as error:
            raise BackendError("Reference script ended before the task finished") from error


class OpenAIBackend:
    """Standard-library client for a local or remote OpenAI-compatible model endpoint."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None = None,
        config: GenerationConfig | None = None,
    ):
        if not base_url.startswith(("http://", "https://")):
            raise ValueError("Model endpoint must use http:// or https://")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.config = config or GenerationConfig()
        self.name = f"openai_compatible:{model}"

    def decide(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], deadline: float
    ) -> Decision:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Task deadline reached")
        prepared, _ = prepare_messages(messages, "openai", self.config.image_max_side)
        payload = {
            "model": self.model,
            "messages": prepared,
            "tools": tools,
            "tool_choice": "auto",
            "max_tokens": self.config.max_tokens,
            "temperature": self.config.temperature,
            "top_p": self.config.top_p,
            "presence_penalty": self.config.presence_penalty,
        }
        # Nonstandard sampling/template parameters belong to the server's configuration.
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(
            self.base_url + "/chat/completions",
            data=json.dumps(payload).encode(),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=remaining) as response:
                result = json.load(response)
        except urllib.error.HTTPError as error:
            raise BackendError(f"Model server returned HTTP {error.code}") from error
        except (urllib.error.URLError, OSError) as error:
            if isinstance(error, TimeoutError) or isinstance(
                getattr(error, "reason", None), TimeoutError
            ):
                raise TimeoutError("Model request timed out") from error
            raise BackendError("Cannot reach model server") from error
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            raise BackendError("Model server returned invalid JSON") from error
        try:
            choice = result["choices"][0]
            if choice.get("finish_reason") == "length":
                raise BackendError("Model output was truncated by its token limit")
            decision = parse_openai_message(choice["message"], tools)
            usage = result.get("usage") or {}
            prompt_tokens = usage.get("prompt_tokens", 0)
            if prompt_tokens + self.config.max_tokens > self.config.max_context_tokens:
                raise BackendError("Context token budget exceeded; no tool calls were applied")
            return Decision(decision.content, decision.tool_calls, usage)
        except (KeyError, IndexError, TypeError) as error:
            raise BackendError("Model server response is missing a valid choice") from error


class MLXBackend:
    """One model load per backend instance; MLX is imported only on this code path."""

    def __init__(
        self, model: str, adapter_path: str | None = None, config: GenerationConfig | None = None
    ):
        try:
            import mlx.core as mx
            from mlx_vlm import load
            from mlx_vlm.generate import stream_generate
        except ImportError as error:
            raise BackendError("Install the optional MLX backend: uv sync --extra mlx") from error
        self.config = config or GenerationConfig()
        self.name = f"mlx_vlm:{model}"
        self.mx = mx
        self.stream_generate = stream_generate
        try:
            self.model, self.processor = load(model, adapter_path=adapter_path)
        except Exception as error:
            raise BackendError(f"Cannot load MLX model ({type(error).__name__})") from error

    def decide(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], deadline: float
    ) -> Decision:
        return self._generate(messages, tools, deadline, parse_tools=True)

    def generate(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], deadline: float
    ) -> Decision:
        return self._generate(messages, tools, deadline, parse_tools=False)

    def _generate(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        deadline: float,
        *,
        parse_tools: bool,
    ) -> Decision:
        config = self.config
        prepared, images = prepare_messages(messages, "hf", config.image_max_side)
        try:
            # Use the model's native template so tools/tool_calls/tool_call_id are preserved.
            prompt = self.processor.apply_chat_template(
                prepared,
                tools=tools,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=config.enable_thinking,
            )
            tokenizer = getattr(self.processor, "tokenizer", self.processor)
            if len(tokenizer.encode(prompt)) + config.max_tokens > config.max_context_tokens:
                raise BackendError("Context token budget exceeded before generation")
            if hasattr(tokenizer, "stopping_criteria"):
                tokenizer.stopping_criteria.reset(self.model.config.eos_token_id)
            kwargs = {
                "max_tokens": config.max_tokens,
                "temperature": config.temperature,
                "top_p": config.top_p,
                "top_k": config.top_k,
                "min_p": config.min_p,
                "presence_penalty": config.presence_penalty,
                "repetition_penalty": config.repetition_penalty,
                "enable_thinking": config.enable_thinking,
            }
            if time.monotonic() >= deadline:
                raise TimeoutError("Task deadline reached before generation")
            chunks = self.stream_generate(
                self.model, self.processor, prompt=prompt, image=images or None, **kwargs
            )
            text_parts: list[str] = []
            last = None
            try:
                for chunk in chunks:
                    last = chunk
                    if time.monotonic() >= deadline:
                        raise TimeoutError("Task deadline reached during generation")
                    if chunk.prompt_tokens + config.max_tokens > config.max_context_tokens:
                        raise BackendError("Image-expanded context token budget exceeded")
                    text_parts.append(chunk.text)
            finally:
                chunks.close()
                self.mx.synchronize()
            if last is None:
                raise BackendError("Model generated no tokens")
            finish_reason = getattr(last, "finish_reason", None)
            if parse_tools and (
                finish_reason == "length"
                or (finish_reason is None and last.generation_tokens >= config.max_tokens)
            ):
                raise BackendError(
                    "Model output reached its token limit; retry with a larger limit"
                )
            text = "".join(text_parts)
            decision = parse_model_text(text, tools) if parse_tools else Decision(content=text)
            usage = {
                "prompt_tokens": last.prompt_tokens,
                "completion_tokens": last.generation_tokens,
                "finish_reason": finish_reason,
            }
            return Decision(decision.content, decision.tool_calls, usage)
        except (BackendError, TimeoutError, ParseError):
            raise
        except Exception as error:
            # Never substitute replay for a model failure.
            raise BackendError(
                f"MLX generation failed ({type(error).__name__}): {error}"
            ) from error
