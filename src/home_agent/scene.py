from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

NONEMPTY_STRING = {"type": "string", "minLength": 1}
SCENE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["scene_id", "input", "devices"],
    "properties": {
        "scene_id": NONEMPTY_STRING,
        "description": {"type": "string"},
        "input": {
            "type": "object",
            "additionalProperties": False,
            "required": ["request"],
            "properties": {
                "request": NONEMPTY_STRING,
                "event": {
                    "type": "object",
                    "required": ["event_id", "device_id", "action", "timestamp"],
                    "properties": {
                        "event_id": NONEMPTY_STRING,
                        "device_id": NONEMPTY_STRING,
                        "action": NONEMPTY_STRING,
                        "timestamp": NONEMPTY_STRING,
                        "payload": {"type": "object"},
                    },
                },
            },
        },
        "devices": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["device_id", "name", "room", "capabilities", "state"],
                "properties": {
                    "device_id": NONEMPTY_STRING,
                    "name": NONEMPTY_STRING,
                    "room": NONEMPTY_STRING,
                    "capabilities": {
                        "type": "array",
                        "items": NONEMPTY_STRING,
                        "uniqueItems": True,
                    },
                    "state": {"type": "object"},
                    "online": {"type": "boolean"},
                    "writable": {"type": "boolean"},
                    "parameter_limits": {"type": "object"},
                },
            },
        },
        "faults": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["tool", "device_id", "on_attempt", "code"],
                "properties": {
                    "tool": NONEMPTY_STRING,
                    "device_id": NONEMPTY_STRING,
                    "on_attempt": {"type": "integer", "minimum": 1},
                    "code": NONEMPTY_STRING,
                    "message": {"type": "string"},
                },
            },
        },
        "cameras": {
            "type": "object",
            "additionalProperties": {
                "type": "object",
                "additionalProperties": False,
                "required": ["dark", "lit", "lighting_device_id"],
                "properties": {
                    "dark": NONEMPTY_STRING,
                    "lit": NONEMPTY_STRING,
                    "lighting_device_id": NONEMPTY_STRING,
                },
            },
        },
        "custom_tools": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["name", "description", "capability", "properties"],
                "properties": {
                    "name": NONEMPTY_STRING,
                    "description": NONEMPTY_STRING,
                    "capability": NONEMPTY_STRING,
                    "properties": {"type": "object", "minProperties": 1},
                    "required": {"type": "array", "items": NONEMPTY_STRING},
                },
            },
        },
        "checks": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "status": {"enum": ["completed", "clarification", "unavailable", "failed"]},
                "device_states": {"type": "object", "additionalProperties": {"type": "object"}},
                "protected_devices": {
                    "type": "array",
                    "items": NONEMPTY_STRING,
                    "uniqueItems": True,
                },
                "notification_count": {"type": "integer", "minimum": 0},
                "required_tools": {"type": "array", "items": NONEMPTY_STRING},
                "forbid_failed_tools": {"type": "array", "items": NONEMPTY_STRING},
            },
        },
    },
}


@dataclass
class Device:
    device_id: str
    name: str
    room: str
    capabilities: list[str]
    state: dict[str, Any]
    online: bool = True
    writable: bool = True
    parameter_limits: dict[str, Any] = field(default_factory=dict)

    def metadata(self) -> dict[str, Any]:
        return {
            "device_id": self.device_id,
            "name": self.name,
            "room": self.room,
            "capabilities": self.capabilities,
            "online": self.online,
            "writable": self.writable,
            "parameter_limits": self.parameter_limits,
        }


@dataclass
class Scene:
    scene_id: str
    request: str
    devices: list[Device]
    event: dict[str, Any] | None = None
    faults: list[dict[str, Any]] = field(default_factory=list)
    cameras: dict[str, dict[str, str]] = field(default_factory=dict)
    custom_tools: list[dict[str, Any]] = field(default_factory=list)
    checks: dict[str, Any] = field(default_factory=dict)
    asset_root: Path = field(default_factory=Path.cwd)

    @classmethod
    def from_dict(cls, data: dict[str, Any], asset_root: Path | None = None) -> Scene:
        Draft202012Validator(SCENE_SCHEMA).validate(data)
        data = copy.deepcopy(data)
        devices = [Device(**row) for row in data["devices"]]
        ids = [device.device_id for device in devices]
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate device IDs in scene")
        event = data["input"].get("event")
        if event:
            if event["device_id"] not in ids:
                raise ValueError("Event references an unknown device")
            timestamp = datetime.fromisoformat(event["timestamp"].replace("Z", "+00:00"))
            if timestamp.tzinfo is None:
                raise ValueError("Event timestamp must include a timezone")
        checks = data.get("checks", {})
        references = set(checks.get("device_states", {})) | set(checks.get("protected_devices", []))
        references.update(fault["device_id"] for fault in data.get("faults", []))
        for camera_id, frames in data.get("cameras", {}).items():
            references.update([camera_id, frames["lighting_device_id"]])
        if references - set(ids):
            raise ValueError(f"Unknown device references: {sorted(references - set(ids))}")
        return cls(
            scene_id=data["scene_id"],
            request=data["input"]["request"],
            devices=devices,
            event=event,
            faults=data.get("faults", []),
            cameras=data.get("cameras", {}),
            custom_tools=data.get("custom_tools", []),
            checks=checks,
            asset_root=(asset_root or Path.cwd()).resolve(),
        )


def load_scene(path: str | Path) -> Scene:
    path = Path(path).resolve()
    with path.open(encoding="utf-8") as file:
        return Scene.from_dict(json.load(file), asset_root=path.parent)
