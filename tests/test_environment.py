from __future__ import annotations

import copy
from pathlib import Path

import pytest
from PIL import Image

from home_agent.environment import HomeEnvironment
from home_agent.scene import Scene, load_scene
from home_agent.types import ToolCall

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def test_busy_failure_is_atomic_and_can_be_retried():
    env = HomeEnvironment(load_scene(EXAMPLES / "ac_recovery.json"))
    before = env.snapshot()
    arguments = {"device_id": "bedroom_ac", "power": True, "temperature_c": 24}
    first = env.execute(ToolCall("set_air_conditioner", arguments))
    assert first.error_code == "DEVICE_BUSY"
    assert env.snapshot() == before
    second = env.execute(ToolCall("set_air_conditioner", arguments))
    assert second.status == "success"
    assert env.devices["bedroom_ac"].state == {"power": True, "mode": "cool", "temperature_c": 24}
    assert env.devices["bedside_light"].state == before["bedside_light"]


@pytest.mark.parametrize(
    "changes",
    [
        {"power": False, "brightness_pct": 101},
        {"brightness_pct": True},
        {"power": "false"},
        {"unexpected": 1},
        {},
    ],
)
def test_invalid_commands_never_partially_update_state(changes):
    env = HomeEnvironment(load_scene(EXAMPLES / "movie.json"))
    before = env.snapshot()
    result = env.execute(ToolCall("set_light", {"device_id": "ceiling_light", **changes}))
    assert result.error_code == "INVALID_ARGUMENTS"
    assert env.snapshot() == before


def test_omitted_fields_are_preserved():
    env = HomeEnvironment(load_scene(EXAMPLES / "movie.json"))
    result = env.execute(ToolCall("set_light", {"device_id": "ceiling_light", "power": False}))
    assert result.data["state"] == {"power": False, "brightness_pct": 80}


@pytest.mark.parametrize("temperature", [float("nan"), float("inf")])
def test_nonfinite_temperature_cannot_bypass_numeric_limits(temperature):
    env = HomeEnvironment(load_scene(EXAMPLES / "relative_ac.json"))
    before = env.snapshot()
    result = env.execute(
        ToolCall(
            "set_air_conditioner",
            {
                "device_id": "bedroom_ac",
                "temperature_c": temperature,
            },
        )
    )
    assert result.error_code == "INVALID_ARGUMENTS"
    assert env.snapshot() == before


def test_instance_limits_are_stricter_than_capability_limits():
    scene = load_scene(EXAMPLES / "relative_ac.json")
    scene.devices[0].parameter_limits = {"temperature_c": {"maximum": 28}}
    env = HomeEnvironment(scene)
    before = env.snapshot()
    result = env.execute(
        ToolCall(
            "set_air_conditioner",
            {
                "device_id": "bedroom_ac",
                "power": False,
                "temperature_c": 30,
            },
        )
    )
    assert result.error_code == "INVALID_ARGUMENTS"
    assert env.snapshot() == before


def test_read_only_and_offline_devices_are_not_modified():
    scene = load_scene(EXAMPLES / "movie.json")
    scene.devices[0].writable = False
    scene.devices[1].online = False
    env = HomeEnvironment(scene)
    before = env.snapshot()
    assert (
        env.execute(
            ToolCall(
                "set_light",
                {
                    "device_id": "ceiling_light",
                    "power": False,
                },
            )
        ).error_code
        == "READ_ONLY"
    )
    assert (
        env.execute(
            ToolCall(
                "set_light",
                {
                    "device_id": "floor_light",
                    "power": True,
                },
            )
        ).error_code
        == "DEVICE_OFFLINE"
    )
    assert env.snapshot() == before


def test_duplicate_call_id_does_not_execute_twice():
    env = HomeEnvironment(load_scene(EXAMPLES / "movie.json"))
    call = ToolCall("set_light", {"device_id": "ceiling_light", "power": False}, "same_id")
    assert env.execute(call).status == "success"
    duplicate = ToolCall("set_light", {"device_id": "ceiling_light", "power": True}, "same_id")
    assert env.execute(duplicate).error_code == "DUPLICATE_CALL"
    assert env.devices["ceiling_light"].state["power"] is False


def test_camera_returns_pixels_selected_from_current_light_state(tmp_path):
    scene = load_scene(EXAMPLES / "doorbell.json")
    for name, color in [("dark.png", "black"), ("lit.png", "white")]:
        Image.new("RGB", (12, 8), color).save(tmp_path / name)
    scene.asset_root = tmp_path
    scene.cameras["entrance_camera"].update(dark="dark.png", lit="lit.png")
    env = HomeEnvironment(scene)
    dark = env.execute(ToolCall("capture_camera", {"device_id": "entrance_camera"}))
    assert dark.status == "success"
    assert dark.images[0].path == str(tmp_path / "dark.png")
    env.execute(ToolCall("set_light", {"device_id": "entrance_light", "power": True}))
    lit = env.execute(ToolCall("capture_camera", {"device_id": "entrance_camera"}))
    assert lit.images[0].path == str(tmp_path / "lit.png")
    assert dark.images[0].asset_id != lit.images[0].asset_id
    assert "path" not in lit.payload()["content"][0]
    assert lit.to_message()["image_paths"] == [str(tmp_path / "lit.png")]


def test_missing_image_is_reported_and_not_replaced_with_text(tmp_path):
    scene = load_scene(EXAMPLES / "doorbell.json")
    scene.asset_root = tmp_path
    env = HomeEnvironment(scene)
    result = env.execute(ToolCall("capture_camera", {"device_id": "entrance_camera"}))
    assert result.error_code == "ASSET_NOT_FOUND"
    assert result.images == ()


def test_notifications_are_local_event_bound_and_deduplicated():
    env = HomeEnvironment(load_scene(EXAMPLES / "doorbell.json"))
    assert (
        env.execute(
            ToolCall(
                "notify_user",
                {
                    "event_id": "another_event",
                    "message": "hello",
                },
            )
        ).error_code
        == "UNKNOWN_EVENT"
    )
    args = {"event_id": "evt_doorbell_001", "message": "Door sensor reports closed."}
    first = env.execute(ToolCall("notify_user", args))
    assert first.data["simulated"] is True
    assert env.execute(ToolCall("notify_user", args)).error_code == "DUPLICATE_NOTIFICATION"
    assert len(env.notifications) == 1


def test_schema_drives_custom_capability_without_agent_changes():
    env = HomeEnvironment(load_scene(EXAMPLES / "custom_capability.json"))
    assert "set_humidifier" in env.registry.definitions
    assert (
        env.execute(
            ToolCall(
                "set_humidifier",
                {
                    "device_id": "study_humidifier",
                    "target_humidity_pct": 90,
                },
            )
        ).error_code
        == "INVALID_ARGUMENTS"
    )
    result = env.execute(
        ToolCall(
            "set_humidifier",
            {
                "device_id": "study_humidifier",
                "power": True,
                "target_humidity_pct": 45,
            },
        )
    )
    assert result.data["state"] == {"power": True, "target_humidity_pct": 45}


def test_scene_and_environment_states_are_independent():
    scene = load_scene(EXAMPLES / "movie.json")
    before = copy.deepcopy(scene.devices[0].state)
    env = HomeEnvironment(scene)
    env.execute(ToolCall("set_light", {"device_id": "ceiling_light", "power": False}))
    assert scene.devices[0].state == before


@pytest.mark.parametrize("mutation", ["duplicate_id", "unknown_goal", "naive_timestamp"])
def test_invalid_scene_references_are_rejected(mutation):
    import json

    data = json.loads((EXAMPLES / "doorbell.json").read_text())
    if mutation == "duplicate_id":
        data["devices"].append(data["devices"][0])
    elif mutation == "unknown_goal":
        data["checks"]["protected_devices"].append("unknown")
    else:
        data["input"]["event"]["timestamp"] = "2026-09-25T22:00:00"
    with pytest.raises(ValueError):
        Scene.from_dict(data)
