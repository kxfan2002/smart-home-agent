from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any
from uuid import uuid4


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: dict[str, Any]
    id: str = field(default_factory=lambda: f"call_{uuid4().hex}")

    def to_message(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": json.dumps(self.arguments, ensure_ascii=False),
            },
        }


@dataclass(frozen=True)
class ImageAsset:
    asset_id: str
    path: str
    mime_type: str

    def descriptor(self) -> dict[str, str]:
        return {"type": "image", "local_asset_id": self.asset_id, "mime_type": self.mime_type}


@dataclass(frozen=True)
class ToolResult:
    tool_call_id: str
    status: str
    data: dict[str, Any] = field(default_factory=dict)
    error_code: str | None = None
    message: str | None = None
    images: tuple[ImageAsset, ...] = ()

    def payload(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "tool_call_id": self.tool_call_id,
            "status": self.status,
            "data": self.data,
        }
        if self.error_code:
            result.update(error_code=self.error_code, message=self.message)
        if self.images:
            result["content"] = [image.descriptor() for image in self.images]
        return result

    def to_message(self) -> dict[str, Any]:
        result = {
            "role": "tool",
            "tool_call_id": self.tool_call_id,
            "content": json.dumps(self.payload(), ensure_ascii=False),
        }
        if self.images:
            result["image_paths"] = [image.path for image in self.images]
        return result


@dataclass(frozen=True)
class Decision:
    content: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    usage: dict[str, Any] = field(default_factory=dict)

    def to_message(self) -> dict[str, Any]:
        result: dict[str, Any] = {"role": "assistant", "content": self.content}
        if self.tool_calls:
            result["tool_calls"] = [call.to_message() for call in self.tool_calls]
        return result


@dataclass
class RunTrace:
    scene_id: str
    backend: str
    status: str = "running"
    final_message: str = ""
    decisions: int = 0
    tool_calls: int = 0
    elapsed_seconds: float = 0.0
    messages: list[dict[str, Any]] = field(default_factory=list)
    tools: list[dict[str, Any]] = field(default_factory=list)
    decision_usage: list[dict[str, Any]] = field(default_factory=list)
    executions: list[dict[str, Any]] = field(default_factory=list)
    initial_state: dict[str, Any] = field(default_factory=dict)
    final_state: dict[str, Any] = field(default_factory=dict)
    notifications: list[dict[str, Any]] = field(default_factory=list)
    checks: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
