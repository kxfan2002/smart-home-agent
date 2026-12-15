from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any

from jsonschema import Draft202012Validator

from home_agent.scene import Device


@dataclass(frozen=True)
class StateTool:
    name: str
    description: str
    capability: str
    properties: dict[str, Any]
    required: list[str] = field(default_factory=list)

    def schema(self, device_ids: list[str]) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "device_id": {"type": "string", "enum": device_ids},
                **copy.deepcopy(self.properties),
            },
            "required": ["device_id", *self.required],
            "additionalProperties": False,
            "minProperties": 2,
        }


def function_tool(name: str, description: str, parameters: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {"name": name, "description": description, "parameters": parameters},
    }


def object_schema(properties: dict[str, Any], required: list[str] | None = None) -> dict:
    return {
        "type": "object",
        "properties": properties,
        "required": required or [],
        "additionalProperties": False,
    }


def default_state_tools() -> list[StateTool]:
    return [
        StateTool(
            "set_light",
            "Set light fields; omitted fields stay unchanged.",
            "light",
            {
                "power": {"type": "boolean"},
                "brightness_pct": {"type": "integer", "minimum": 0, "maximum": 100},
            },
        ),
        StateTool(
            "set_curtain",
            "Set curtain position: 0 fully closed, 100 fully open.",
            "curtain",
            {"position_pct": {"type": "integer", "minimum": 0, "maximum": 100}},
            ["position_pct"],
        ),
        StateTool(
            "set_air_conditioner",
            "Set AC fields; omitted fields stay unchanged.",
            "air_conditioner",
            {
                "power": {"type": "boolean"},
                "mode": {"enum": ["cool", "heat", "auto", "fan", "dry"]},
                "temperature_c": {"type": "number", "minimum": 16, "maximum": 32},
            },
        ),
        StateTool(
            "set_fan",
            "Set fan power or speed (1 to 5).",
            "fan",
            {
                "power": {"type": "boolean"},
                "speed": {"type": "integer", "minimum": 1, "maximum": 5},
            },
        ),
        StateTool(
            "set_plug",
            "Switch a smart plug on or off.",
            "plug",
            {"power": {"type": "boolean"}},
            ["power"],
        ),
    ]


class ToolRegistry:
    def __init__(self, devices: dict[str, Device], custom_tools: list[dict[str, Any]]):
        self.devices = devices
        self.state_tools: dict[str, StateTool] = {}
        self.definitions: dict[str, dict[str, Any]] = {}
        self._add(
            function_tool(
                "list_devices",
                "Discover registered devices, capabilities and parameter limits.",
                object_schema({"room": {"type": "string"}, "capability": {"type": "string"}}),
            )
        )
        self._add(
            function_tool(
                "get_device_state",
                "Read the current state of an online registered device.",
                object_schema(
                    {"device_id": {"type": "string", "enum": list(devices)}}, ["device_id"]
                ),
            )
        )
        if any("camera" in device.capabilities for device in devices.values()):
            self._add(
                function_tool(
                    "capture_camera",
                    "Capture a current image. Inspect the returned image.",
                    object_schema(
                        {"device_id": {"type": "string", "enum": self.ids("camera")}}, ["device_id"]
                    ),
                )
            )
        self._add(
            function_tool(
                "notify_user",
                "Record one local simulated notification linked to an event.",
                object_schema(
                    {
                        "event_id": {"type": "string", "minLength": 1},
                        "message": {"type": "string", "minLength": 1},
                    },
                    ["event_id", "message"],
                ),
            )
        )
        self._add(
            function_tool(
                "finish_task",
                "End the task. Clarify ambiguous requests before making changes.",
                object_schema(
                    {
                        "status": {"enum": ["completed", "clarification", "unavailable", "failed"]},
                        "message": {"type": "string", "minLength": 1},
                    },
                    ["status", "message"],
                ),
            )
        )
        for tool in default_state_tools():
            if self.ids(tool.capability):
                self.register_state_tool(tool)
        for row in custom_tools:
            self.register_state_tool(StateTool(**row))

    def ids(self, capability: str) -> list[str]:
        return [key for key, device in self.devices.items() if capability in device.capabilities]

    def _add(self, definition: dict[str, Any]) -> None:
        function = definition["function"]
        if function["name"] in self.definitions:
            raise ValueError(f"Duplicate tool name: {function['name']}")
        Draft202012Validator.check_schema(function["parameters"])
        self.definitions[function["name"]] = definition

    def register_state_tool(self, tool: StateTool) -> None:
        if "device_id" in tool.properties or not set(tool.required) <= set(tool.properties):
            raise ValueError(f"Invalid state fields for {tool.name}")
        device_ids = self.ids(tool.capability)
        if not device_ids:
            raise ValueError(f"No device implements capability {tool.capability}")
        self._add(function_tool(tool.name, tool.description, tool.schema(device_ids)))
        self.state_tools[tool.name] = tool

    def schemas(self) -> list[dict[str, Any]]:
        return copy.deepcopy(list(self.definitions.values()))

    def validate(self, name: str, arguments: dict[str, Any]) -> None:
        definition = self.definitions[name]
        Draft202012Validator(definition["function"]["parameters"]).validate(arguments)
