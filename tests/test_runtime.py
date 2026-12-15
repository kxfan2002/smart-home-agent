from __future__ import annotations

import copy
import time
from pathlib import Path

import pytest
from PIL import Image

from home_agent.agent import Agent, AgentConfig
from home_agent.backends import ReplayBackend
from home_agent.environment import HomeEnvironment
from home_agent.queue import TaskQueue
from home_agent.scene import load_scene
from home_agent.types import Decision, ToolCall

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.mark.parametrize(
    "name",
    ["movie", "ac_recovery", "relative_ac", "ambiguous_lamp", "unavailable", "custom_capability"],
)
def test_reference_flows_complete_through_the_real_executor(name):
    scene = load_scene(EXAMPLES / f"{name}.json")
    backend = ReplayBackend.from_file(EXAMPLES / "reference" / f"{name}.json")
    trace = Agent(backend).run(HomeEnvironment(scene))
    assert trace.checks["passed"] is True, trace.to_dict()
    assert trace.backend == "reference_replay"
    assert trace.tool_calls == len(trace.executions)
    assert trace.messages[-1]["role"] == "tool"


def test_doorbell_flow_preserves_indoor_states_and_attaches_both_images(tmp_path):
    scene = load_scene(EXAMPLES / "doorbell.json")
    for name, color in [("dark.png", "black"), ("lit.png", "white")]:
        Image.new("RGB", (20, 10), color).save(tmp_path / name)
    scene.asset_root = tmp_path
    scene.cameras["entrance_camera"].update(dark="dark.png", lit="lit.png")
    backend = ReplayBackend.from_file(EXAMPLES / "reference" / "doorbell.json")
    trace = Agent(backend).run(HomeEnvironment(scene))
    assert trace.checks["passed"] is True
    assert len(trace.notifications) == 1
    assert trace.final_state["entrance_light"] == {"power": True, "brightness_pct": 80}
    observations = [message for message in trace.messages if message.get("image_paths")]
    assert len(observations) == 2
    assert observations[0]["image_paths"] != observations[1]["image_paths"]


def test_transient_protected_state_changes_fail_even_if_restored():
    scene = load_scene(EXAMPLES / "unavailable.json")
    backend = ReplayBackend(
        [
            {
                "tool_calls": [
                    {"name": "set_light", "arguments": {"device_id": "study_lamp", "power": True}}
                ]
            },
            {
                "tool_calls": [
                    {"name": "set_light", "arguments": {"device_id": "study_lamp", "power": False}}
                ]
            },
            {
                "tool_calls": [
                    {
                        "name": "finish_task",
                        "arguments": {"status": "unavailable", "message": "No garage door found."},
                    }
                ]
            },
        ]
    )
    trace = Agent(backend).run(HomeEnvironment(scene))
    assert trace.final_state == trace.initial_state
    assert trace.checks["passed"] is False
    assert any("changed during execution" in reason for reason in trace.checks["reasons"])


def test_model_gets_feedback_but_no_private_checks_or_fault_scripts():
    scene = load_scene(EXAMPLES / "ac_recovery.json")

    class InspectingBackend:
        name = "test_backend"
        calls = 0

        def decide(self, messages, tools, deadline):
            self.calls += 1
            assert all("checks" not in message and "faults" not in message for message in messages)
            if self.calls == 1:
                assert "DEVICE_BUSY" not in str(messages)
                return Decision(
                    tool_calls=(
                        ToolCall(
                            "set_air_conditioner",
                            {
                                "device_id": "bedroom_ac",
                                "power": True,
                                "temperature_c": 24,
                            },
                        ),
                    )
                )
            assert messages[-1]["role"] == "tool"
            assert "DEVICE_BUSY" in messages[-1]["content"]
            return Decision(
                tool_calls=(
                    ToolCall(
                        "finish_task",
                        {
                            "status": "failed",
                            "message": "Observed device busy.",
                        },
                    ),
                )
            )

    backend = InspectingBackend()
    trace = Agent(backend).run(HomeEnvironment(scene))
    assert backend.calls == 2
    assert trace.status == "failed"
    assert trace.final_state == trace.initial_state


def test_decision_budget_stops_a_nonterminating_agent():
    scene = load_scene(EXAMPLES / "movie.json")

    class QueryBackend:
        name = "test_query"

        def decide(self, messages, tools, deadline):
            return Decision(tool_calls=(ToolCall("list_devices", {}),))

    trace = Agent(QueryBackend(), AgentConfig(max_decisions=2)).run(HomeEnvironment(scene))
    assert trace.status == "max_decisions"
    assert trace.decisions == trace.tool_calls == 2


def test_late_model_response_is_discarded_before_any_state_change():
    scene = load_scene(EXAMPLES / "movie.json")

    class SlowBackend:
        name = "test_slow"

        def decide(self, messages, tools, deadline):
            time.sleep(0.02)
            return Decision(
                tool_calls=(
                    ToolCall(
                        "set_light",
                        {
                            "device_id": "ceiling_light",
                            "power": False,
                        },
                    ),
                )
            )

    trace = Agent(SlowBackend(), AgentConfig(timeout_seconds=0.005)).run(HomeEnvironment(scene))
    assert trace.status == "timeout"
    assert trace.final_state == trace.initial_state
    assert trace.executions == []


def test_ambiguous_finish_and_control_in_one_decision_execute_neither():
    scene = load_scene(EXAMPLES / "movie.json")
    backend = ReplayBackend(
        [
            {
                "tool_calls": [
                    {
                        "name": "set_light",
                        "arguments": {"device_id": "ceiling_light", "power": False},
                    },
                    {
                        "name": "finish_task",
                        "arguments": {"status": "completed", "message": "Done"},
                    },
                ]
            }
        ]
    )
    trace = Agent(backend).run(HomeEnvironment(scene))
    assert trace.status == "parse_error"
    assert trace.final_state == trace.initial_state


def test_external_event_queue_deduplicates_before_model_execution():
    scene = load_scene(EXAMPLES / "doorbell.json")
    queue = TaskQueue()
    assert queue.submit(scene) is True
    assert queue.submit(scene) is False
    backend = ReplayBackend(
        [
            {
                "tool_calls": [
                    {
                        "name": "finish_task",
                        "arguments": {
                            "status": "failed",
                            "message": "Test event consumption only.",
                        },
                    }
                ]
            }
        ]
    )
    agent = Agent(backend)
    assert agent.run_next(queue).decisions == 1
    assert agent.run_next(queue) is None
    assert queue.submit(scene) is False
    new_scene = copy.deepcopy(scene)
    new_scene.event["event_id"] = "new_event"
    assert queue.submit(new_scene) is True


def test_text_requests_are_fifo_and_are_not_event_deduplicated():
    queue = TaskQueue()
    first, second = load_scene(EXAMPLES / "movie.json"), load_scene(EXAMPLES / "relative_ac.json")
    assert queue.submit(first) and queue.submit(first) and queue.submit(second)
    assert [queue.pop().scene_id for _ in range(3)] == [
        first.scene_id,
        first.scene_id,
        second.scene_id,
    ]
    assert queue.pop() is None
