from __future__ import annotations

import copy
import hashlib
import json
from collections import Counter
from typing import Any

from jsonschema import Draft202012Validator, ValidationError
from PIL import Image

from home_agent.scene import Scene
from home_agent.tools import ToolRegistry
from home_agent.types import ImageAsset, ToolCall, ToolResult


class DeviceError(Exception):
    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(message)


class HomeEnvironment:
    """All operations are simulated; there are no network/device side effects."""

    def __init__(self, scene: Scene):
        self.scene = scene
        self.devices = {device.device_id: copy.deepcopy(device) for device in scene.devices}
        self.registry = ToolRegistry(self.devices, scene.custom_tools)
        self.notifications: list[dict[str, Any]] = []
        self.executions: list[dict[str, Any]] = []
        self._seen_calls: set[str] = set()
        self._attempts: Counter = Counter()

    def snapshot(self) -> dict[str, Any]:
        return {key: copy.deepcopy(device.state) for key, device in self.devices.items()}

    def execute(self, call: ToolCall) -> ToolResult:
        before = self.snapshot()
        try:
            if call.id in self._seen_calls:
                raise DeviceError("DUPLICATE_CALL", "A tool call ID may be executed only once.")
            self._seen_calls.add(call.id)
            if call.name not in self.registry.definitions:
                raise DeviceError("UNKNOWN_TOOL", f"Unknown tool: {call.name}")
            try:
                json.dumps(call.arguments, allow_nan=False)
            except (ValueError, TypeError) as error:
                raise DeviceError(
                    "INVALID_ARGUMENTS", "Arguments must contain finite JSON values."
                ) from error
            self.registry.validate(call.name, call.arguments)
            data, images = self._dispatch(call)
            result = ToolResult(call.id, "success", data=data, images=images)
        except ValidationError as error:
            result = ToolResult(
                call.id, "error", error_code="INVALID_ARGUMENTS", message=error.message
            )
        except DeviceError as error:
            result = ToolResult(call.id, "error", error_code=error.code, message=str(error))
        self.executions.append(
            {
                "call": {
                    "id": call.id,
                    "name": call.name,
                    "arguments": copy.deepcopy(call.arguments),
                },
                "result": result.payload(),
                "state_before": before,
                "state_after": self.snapshot(),
            }
        )
        return result

    def _dispatch(self, call: ToolCall) -> tuple[dict[str, Any], tuple[ImageAsset, ...]]:
        args = call.arguments
        if call.name == "finish_task":
            return dict(args), ()
        if call.name == "list_devices":
            devices = [
                device.metadata()
                for device in self.devices.values()
                if ("room" not in args or device.room == args["room"])
                and ("capability" not in args or args["capability"] in device.capabilities)
            ]
            return {"devices": copy.deepcopy(devices)}, ()
        if call.name == "notify_user":
            return self._notify(args), ()
        device = self.devices[args["device_id"]]  # The runtime schema restricts the IDs.
        if not device.online:
            raise DeviceError("DEVICE_OFFLINE", f"Device {device.device_id} is offline.")
        if call.name == "get_device_state":
            return {"device_id": device.device_id, "state": copy.deepcopy(device.state)}, ()
        if call.name == "capture_camera":
            return {"device_id": device.device_id}, (self._capture(device.device_id),)
        tool = self.registry.state_tools[call.name]
        if tool.capability not in device.capabilities:
            raise DeviceError("UNSUPPORTED_CAPABILITY", "Device does not support this operation.")
        if not device.writable:
            raise DeviceError("READ_ONLY", f"Device {device.device_id} is read-only.")
        changes = {key: value for key, value in args.items() if key != "device_id"}
        for key, value in changes.items():
            if key in device.parameter_limits:
                Draft202012Validator(device.parameter_limits[key]).validate(value)
        self._attempts[(call.name, device.device_id)] += 1
        for fault in self.scene.faults:
            if (
                fault["tool"] == call.name
                and fault["device_id"] == device.device_id
                and fault["on_attempt"] == self._attempts[(call.name, device.device_id)]
            ):
                raise DeviceError(fault["code"], fault.get("message", "Command was not applied."))
        # All validation and injected failures occur before the atomic state update.
        device.state.update(copy.deepcopy(changes))
        return {"device_id": device.device_id, "state": copy.deepcopy(device.state)}, ()

    def _capture(self, device_id: str) -> ImageAsset:
        frames = self.scene.cameras.get(device_id)
        if not frames:
            raise DeviceError("ASSET_NOT_FOUND", "No camera images are configured for this device.")
        light = self.devices[frames["lighting_device_id"]]
        illuminated = light.state.get("power", False) and light.state.get("brightness_pct", 100) > 0
        path = (self.scene.asset_root / frames["lit" if illuminated else "dark"]).resolve()
        if not path.is_file():
            raise DeviceError("ASSET_NOT_FOUND", "Configured camera image does not exist.")
        try:
            with Image.open(path) as image:
                mime_type = Image.MIME.get(image.format, "image/png")
                image.verify()
        except (OSError, ValueError) as error:
            raise DeviceError("INVALID_IMAGE", "Camera asset is not a valid image.") from error
        asset_id = "frame_" + hashlib.sha256(path.read_bytes()).hexdigest()[:20]
        return ImageAsset(asset_id, str(path), mime_type)

    def _notify(self, arguments: dict[str, Any]) -> dict[str, Any]:
        event = self.scene.event
        if not event or event["event_id"] != arguments["event_id"]:
            raise DeviceError(
                "UNKNOWN_EVENT", "Notification must refer to the current input event."
            )
        if any(row["event_id"] == arguments["event_id"] for row in self.notifications):
            raise DeviceError("DUPLICATE_NOTIFICATION", "This event has already been notified.")
        notification = {
            "notification_id": f"notification_{len(self.notifications) + 1}",
            **arguments,
            "delivered": True,
            "simulated": True,
        }
        self.notifications.append(notification)
        return copy.deepcopy(notification)
