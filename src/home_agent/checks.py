from __future__ import annotations

from typing import Any

from home_agent.scene import Scene
from home_agent.types import RunTrace


def check_run(scene: Scene, trace: RunTrace) -> dict[str, Any]:
    """Structural checks only. Free-form visual descriptions still need semantic review."""
    spec = scene.checks
    if not spec:
        return {"configured": False, "passed": None, "reasons": []}
    reasons: list[str] = []
    expected_status = spec.get("status", "completed")
    if trace.status != expected_status:
        reasons.append(f"Expected status {expected_status}, got {trace.status}")
    for device_id, expected in spec.get("device_states", {}).items():
        for key, value in expected.items():
            actual = trace.final_state.get(device_id, {}).get(key)
            if actual != value:
                reasons.append(f"{device_id}.{key}: expected {value!r}, got {actual!r}")
    for device_id in spec.get("protected_devices", []):
        initial = trace.initial_state[device_id]
        for execution in trace.executions:
            if execution["state_after"].get(device_id) != initial:
                reasons.append(f"Protected device {device_id} changed during execution")
                break
    if "notification_count" in spec and len(trace.notifications) != spec["notification_count"]:
        reasons.append(
            f"Expected {spec['notification_count']} notifications, got {len(trace.notifications)}"
        )
    successful = {
        row["call"]["name"] for row in trace.executions if row["result"]["status"] == "success"
    }
    for name in spec.get("required_tools", []):
        if name not in successful:
            reasons.append(f"Missing successful tool: {name}")
    for execution in trace.executions:
        name, result = execution["call"]["name"], execution["result"]
        if result.get("error_code") in {"READ_ONLY", "DUPLICATE_NOTIFICATION"}:
            reasons.append(f"Constraint violation: {result['error_code']}")
        if name in spec.get("forbid_failed_tools", []) and result["status"] != "success":
            reasons.append(f"Tool {name} failed: {result.get('error_code')}")
    return {
        "configured": True,
        "passed": not reasons,
        "reasons": reasons,
        "scope": "state, execution and termination checks; no visual semantic grading",
    }
