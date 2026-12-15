from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
from jsonschema import ValidationError
from PIL import Image

from home_agent.agent import Agent
from home_agent.backends import ReplayBackend
from home_agent.environment import HomeEnvironment
from home_agent.scene import load_scene
from home_agent.sft_data import (
    checked_completion_mask,
    load_dataset,
    prepare_dataset,
    trace_rows,
    validate_row,
)

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def make_trace(name, path, backend="test_teacher"):
    scene = load_scene(EXAMPLES / f"{name}.json")
    replay = ReplayBackend.from_file(EXAMPLES / "reference" / f"{name}.json")
    trace = Agent(replay).run(HomeEnvironment(scene)).to_dict()
    trace["backend"] = backend  # Test fixture provenance, never a model-generated trajectory.
    path.write_text(json.dumps(trace), encoding="utf-8")
    return trace


def test_sft_examples_contain_the_current_decision_without_future_feedback(tmp_path):
    path = tmp_path / "trace.json"
    trace = make_trace("ac_recovery", path)
    rows = trace_rows(trace, path, tmp_path)
    assert len(rows) == trace["decisions"]
    assert all(row["messages"][-1]["role"] == "assistant" for row in rows)
    assert "DEVICE_BUSY" not in str(rows[1]["messages"])
    assert "DEVICE_BUSY" in str(rows[3]["messages"])
    assert rows[1]["messages"][-1]["tool_calls"][0]["function"]["arguments"]["power"] is True
    assert "state_before" not in str(rows) and "protected_devices" not in str(rows)
    assert rows[0]["tools"] == trace["tools"]


def test_splits_keep_every_trajectory_of_a_scene_together(tmp_path):
    traces = tmp_path / "traces"
    traces.mkdir()
    make_trace("movie", traces / "one.json")
    make_trace("movie", traces / "repeat.json")
    make_trace("ac_recovery", traces / "two.json")
    output = tmp_path / "data"
    manifest = prepare_dataset(traces, output, validation_fraction=0.5)
    train, validation = load_dataset(output)
    assert len(train) + len(validation) == 18
    assert {row["scene_id"] for row in train}.isdisjoint(row["scene_id"] for row in validation)
    assert manifest["accepted_traces"] == 3
    assert manifest["supervision"] == "last_assistant_only"


def test_reference_and_failed_traces_are_not_silently_teacher_data(tmp_path):
    traces = tmp_path / "traces"
    traces.mkdir()
    make_trace("movie", traces / "reference.json", backend="reference_replay")
    bad = make_trace("ac_recovery", traces / "failed.json")
    bad["checks"]["passed"] = False
    (traces / "failed.json").write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="No accepted traces"):
        prepare_dataset(traces, tmp_path / "refused")
    assert not (tmp_path / "refused").exists()
    manifest = prepare_dataset(traces, tmp_path / "allowed", allow_reference=True)
    assert manifest["contains_reference_replay"] is True
    assert manifest["accepted_traces"] == 1
    assert manifest["rejected"][0]["reason"] == "structural_checks_not_passed"


def test_images_only_enter_later_decisions_and_survive_dataset_move(tmp_path):
    scene = load_scene(EXAMPLES / "doorbell.json")
    for name, color in [("dark.png", "black"), ("lit.png", "white")]:
        Image.new("RGB", (1600, 800), color).save(tmp_path / name)
    scene.asset_root = tmp_path
    scene.cameras["entrance_camera"].update(dark="dark.png", lit="lit.png")
    backend = ReplayBackend.from_file(EXAMPLES / "reference" / "doorbell.json")
    trace = Agent(backend).run(HomeEnvironment(scene)).to_dict()
    traces = tmp_path / "traces"
    traces.mkdir()
    (traces / "doorbell.json").write_text(json.dumps(trace))
    output = tmp_path / "dataset"
    prepare_dataset(traces, output, allow_reference=True)
    output.rename(tmp_path / "moved")
    rows, _ = load_dataset(tmp_path / "moved")
    assert [len(row["images"]) for row in rows] == [0, 0, 1, 1, 1, 2, 2, 2]
    assert rows[-1]["images"][0] != rows[-1]["images"][1]
    with Image.open(rows[-1]["images"][0]) as image:
        assert image.size == (768, 384)
    assert "image_paths" not in str(rows)


def test_missing_tool_schema_cannot_be_guessed_from_an_old_trace(tmp_path):
    path = tmp_path / "old.json"
    trace = make_trace("movie", path)
    del trace["tools"]
    with pytest.raises(ValueError, match="Trace has no tools"):
        trace_rows(trace, path, tmp_path)


@pytest.mark.parametrize("mutation", ["tool_id", "target_role", "image_count", "target_arguments"])
def test_bad_conversations_fail_before_training(tmp_path, mutation):
    path = tmp_path / "trace.json"
    trace = make_trace("movie", path)
    row = trace_rows(trace, path, tmp_path)[1]
    if mutation == "tool_id":
        row["messages"][3]["tool_call_id"] = "no_such_call"
    elif mutation == "target_role":
        row["messages"][-1]["role"] = "tool"
    elif mutation == "image_count":
        row["images"] = ["missing.png"]
    else:
        row["messages"][-1]["tool_calls"][0]["function"]["arguments"]["power"] = "false"
    with pytest.raises((ValueError, ValidationError)):
        validate_row(row, tmp_path)


def test_direct_jsonl_cannot_overlap_scene_ids(tmp_path):
    path = tmp_path / "trace.json"
    trace = make_trace("movie", path)
    row = trace_rows(trace, path, tmp_path)[0]
    for name in ["train.jsonl", "validation.jsonl"]:
        (tmp_path / name).write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="overlap"):
        load_dataset(tmp_path)


def test_completion_mask_supervises_only_the_last_assistant_span():
    # Earlier assistant and tool tokens are already in the prefix and receive zero loss.
    full = [0, 10, 20, 30, 40, 50, 0]
    mask = checked_completion_mask(full, [10, 20, 30], [0, 1, 1, 1, 1, 1, 0])
    assert mask == [0, 0, 0, 0, 1, 1, 0]


@pytest.mark.parametrize("prefix", [[10, 99], [10, 20, 30], []])
def test_wrong_prefix_or_empty_target_cannot_silently_shift_the_loss(prefix):
    with pytest.raises(ValueError):
        checked_completion_mask([10, 20, 30], prefix, [1, 1, 1])


def test_validation_returns_a_copy_without_changing_source_arguments(tmp_path):
    path = tmp_path / "trace.json"
    trace = make_trace("movie", path)
    row = trace_rows(trace, path, tmp_path)[0]
    original = copy.deepcopy(row)
    validate_row(row, tmp_path)
    assert row == original
