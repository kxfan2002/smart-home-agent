from __future__ import annotations

import json
from pathlib import Path

from home_agent.cli import main

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def test_cli_replay_saves_an_explicitly_labeled_trace(tmp_path, capsys):
    output = tmp_path / "trace.json"
    result = main(
        [
            "run",
            str(EXAMPLES / "movie.json"),
            "--backend",
            "replay",
            "--script",
            str(EXAMPLES / "reference" / "movie.json"),
            "--output",
            str(output),
        ]
    )
    assert result == 0
    summary = json.loads(capsys.readouterr().out)
    trace = json.loads(output.read_text())
    assert summary["checks"]["passed"] is True
    assert trace["backend"] == "reference_replay"
    assert trace["final_state"]["floor_light"] == {"power": True, "brightness_pct": 20}


def test_inspect_exposes_public_schema_without_private_checks(capsys):
    assert main(["inspect", str(EXAMPLES / "ac_recovery.json")]) == 0
    result = json.loads(capsys.readouterr().out)
    assert "checks" not in result and "faults" not in result
    assert any(tool["function"]["name"] == "set_air_conditioner" for tool in result["tools"])


def test_invalid_images_cannot_pass_the_doorbell_example(tmp_path, capsys):
    output = tmp_path / "trace.json"
    assert (
        main(
            [
                "run",
                str(EXAMPLES / "doorbell.json"),
                "--backend",
                "replay",
                "--script",
                str(EXAMPLES / "reference" / "doorbell.json"),
                "--output",
                str(output),
            ]
        )
        == 1
    )
    trace = json.loads(output.read_text())
    assert trace["checks"]["passed"] is False
    assert any("capture_camera" in reason for reason in trace["checks"]["reasons"])
