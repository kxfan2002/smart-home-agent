from __future__ import annotations

import json
import time

from PIL import Image

from home_agent.cli import main
from home_agent.predict import predict_requests, read_requests
from home_agent.sft_data import load_dataset
from home_agent.types import Decision


def test_training_accepts_one_jsonl_file_and_trains_each_assistant_turn(tmp_path):
    data = tmp_path / "train.jsonl"
    data.write_text(
        json.dumps(
            {
                "messages": [
                    {"role": "user", "content": "First request"},
                    {"role": "assistant", "content": "First answer"},
                    {"role": "user", "content": "Second request"},
                    {"role": "assistant", "content": "Second answer"},
                ]
            }
        )
        + "\n"
    )
    train, validation = load_dataset(data)
    assert validation == [] and len(train) == 2
    assert len(train[0]["messages"]) == 2
    assert "Second answer" not in str(train[0])
    assert len(train[1]["messages"]) == 4


def test_train_cli_needs_only_model_and_data_paths(tmp_path, capsys):
    data = tmp_path / "train.jsonl"
    data.write_text(json.dumps({"prompt": "Turn on lamp", "completion": "OK"}) + "\n")
    assert (
        main(
            [
                "sft",
                "train",
                "--model",
                "/local/model",
                "--data",
                str(data),
                "--output",
                str(tmp_path / "adapter"),
                "--epochs",
                "1",
                "--dry-run",
            ]
        )
        == 0
    )
    output = json.loads(capsys.readouterr().out)
    assert output["config"]["model"] == "/local/model"
    assert output["plan"]["train_rows"] == output["plan"]["microsteps"] == 1
    assert not (tmp_path / "adapter").exists()


def test_predict_removes_reference_and_resolves_real_image_input(tmp_path):
    image_path = tmp_path / "image.png"
    Image.new("RGB", (8, 8), "blue").save(image_path)
    data = tmp_path / "input.jsonl"
    data.write_text(
        json.dumps(
            {
                "id": "image",
                "messages": [
                    {
                        "role": "user",
                        "content": [{"type": "image"}, {"type": "text", "text": "What color?"}],
                    },
                    {"role": "assistant", "content": "REFERENCE MUST NOT BE INPUT"},
                ],
                "images": ["image.png"],
            }
        )
        + "\n"
    )
    requests = read_requests(data)
    assert requests[0]["messages"][0]["content"][0]["image"] == str(image_path)
    assert "REFERENCE MUST NOT BE INPUT" not in str(requests[0]["messages"])

    class Backend:
        name = "unit_test_backend"

        def decide(self, messages, tools, deadline):
            assert deadline > time.monotonic()
            assert "REFERENCE MUST NOT BE INPUT" not in str(messages)
            return Decision(content="Blue")

    output = tmp_path / "predictions.jsonl"
    result = predict_requests(requests, Backend(), output)
    assert result["succeeded"] == 1
    row = json.loads(output.read_text())
    assert row["assistant"]["content"] == "Blue"
    assert row["reference"]["content"] == "REFERENCE MUST NOT BE INPUT"
