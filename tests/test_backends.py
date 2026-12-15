from __future__ import annotations

import io
import json
import sys
import time
from types import ModuleType, SimpleNamespace

import pytest
from PIL import Image

from home_agent.backends import GenerationConfig, MLXBackend, OpenAIBackend, prepare_messages
from home_agent.parsing import ParseError, parse_model_text, parse_openai_message


@pytest.mark.parametrize(
    "text",
    [
        '<tool_call>{"name":"set_light","arguments":{"device_id":"lamp","power":true}}</tool_call>',
        "<think>ignored</think><tool_call><function=set_light><parameter=device_id>lamp</parameter>"
        "<parameter=power>true</parameter></function></tool_call>",
        'prompt already opened thinking</think><tool_call>{"name":"set_light",'
        '"arguments":{"device_id":"lamp","power":true}}</tool_call>',
    ],
)
def test_qwen_tool_call_formats(text):
    decision = parse_model_text(text)
    assert decision.tool_calls[0].name == "set_light"
    assert decision.tool_calls[0].arguments == {"device_id": "lamp", "power": True}
    assert "ignored" not in decision.content


@pytest.mark.parametrize(
    "text",
    [
        '<tool_call>{"name":"set_light"}',
        "<think>unfinished",
        "<tool_call>{bad json}</tool_call>",
        "<tool_call><function=x><parameter=a>1</parameter><parameter=a>2</parameter>"
        "</function></tool_call>",
        "<tool_call><function=x>unparsed data</function></tool_call>",
        "<tool_call>[]</tool_call>",
        "",
    ],
)
def test_malformed_calls_do_not_become_final_responses(text):
    with pytest.raises(ParseError):
        parse_model_text(text)


def test_native_openai_tool_call_preserves_id_and_parses_json_arguments():
    result = parse_openai_message(
        {
            "content": None,
            "tool_calls": [
                {
                    "id": "call_native",
                    "function": {"name": "list_devices", "arguments": "{}"},
                }
            ],
        }
    )
    assert result.tool_calls[0].id == "call_native"
    assert result.tool_calls[0].arguments == {}


@pytest.mark.parametrize("literal,expected", [("True", True), ("False", False)])
def test_qwen_native_scalar_literals_and_numeric_device_ids_follow_schema(literal, expected):
    tools = [
        {
            "type": "function",
            "function": {
                "name": "set_light",
                "parameters": {
                    "type": "object",
                    "properties": {"device_id": {"type": "string"}, "power": {"type": "boolean"}},
                },
            },
        }
    ]
    text = (
        "<tool_call><function=set_light><parameter=device_id>123</parameter>"
        f"<parameter=power>{literal}</parameter></function></tool_call>"
    )
    call = parse_model_text(text, tools).tool_calls[0]
    assert call.arguments == {"device_id": "123", "power": expected}


def test_native_json_arguments_remain_strict_instead_of_coercing_invalid_types():
    result = parse_openai_message(
        {
            "tool_calls": [
                {
                    "id": "call_bad",
                    "function": {
                        "name": "set_light",
                        "arguments": '{"device_id":"123","power":"False"}',
                    },
                }
            ]
        }
    )
    assert result.tool_calls[0].arguments["power"] == "False"


def test_images_are_resized_and_attached_as_pixels_without_destroying_tool_messages(tmp_path):
    path = tmp_path / "frame.png"
    Image.new("RGB", (1600, 800), "black").save(path)
    messages = [
        {
            "role": "tool",
            "tool_call_id": "camera_call",
            "content": "camera result",
            "image_paths": [str(path)],
        }
    ]
    hf, images = prepare_messages(messages, "hf")
    assert hf[0] == {"role": "tool", "tool_call_id": "camera_call", "content": "camera result"}
    assert hf[1]["content"][1] == {"type": "image"}
    assert images[0].size == (768, 384)
    wire, _ = prepare_messages(messages, "openai")
    assert wire[1]["content"][1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert messages[0]["image_paths"] == [str(path)]


def test_openai_client_sends_tools_and_records_native_response(monkeypatch):
    observed = {}

    def urlopen(request, timeout):
        observed.update(url=request.full_url, payload=json.loads(request.data), timeout=timeout)
        return io.BytesIO(
            json.dumps(
                {
                    "choices": [
                        {
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "tool_calls": [
                                    {
                                        "id": "server_call",
                                        "function": {"name": "list_devices", "arguments": "{}"},
                                    }
                                ],
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 10},
                }
            ).encode()
        )

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    tools = [{"type": "function", "function": {"name": "list_devices"}}]
    backend = OpenAIBackend("http://127.0.0.1:8000/v1", "local-model")
    decision = backend.decide(
        [{"role": "user", "content": "List devices"}], tools, time.monotonic() + 10
    )
    assert decision.tool_calls[0].id == "server_call"
    assert observed["url"] == "http://127.0.0.1:8000/v1/chat/completions"
    assert observed["payload"]["tools"] == tools
    assert "Authorization" not in observed["payload"]
    assert decision.usage["prompt_tokens"] == 50


def test_mlx_backend_uses_native_tools_template_and_streamed_calls(monkeypatch):
    observed = {}
    mlx, core = ModuleType("mlx"), ModuleType("mlx.core")
    vlm, generation = ModuleType("mlx_vlm"), ModuleType("mlx_vlm.generate")

    class Processor:
        tokenizer = SimpleNamespace(
            encode=lambda text: [1, 2, 3],
            stopping_criteria=SimpleNamespace(reset=lambda ids: observed.update(eos_ids=ids)),
        )

        def apply_chat_template(self, messages, **kwargs):
            observed.update(messages=messages, template_kwargs=kwargs)
            return "rendered prompt"

    def stream_generate(model, processor, **kwargs):
        observed["generation_kwargs"] = kwargs
        yield SimpleNamespace(
            text='<tool_call>{"name":"list_devices",', prompt_tokens=3, generation_tokens=10
        )
        yield SimpleNamespace(
            text='"arguments":{}}</tool_call>', prompt_tokens=3, generation_tokens=20
        )

    core.synchronize = lambda: observed.update(synchronized=True)
    vlm.load = lambda model, adapter_path: (
        SimpleNamespace(config=SimpleNamespace(eos_token_id=[151645])),
        Processor(),
    )
    generation.stream_generate = stream_generate
    monkeypatch.setitem(sys.modules, "mlx", mlx)
    monkeypatch.setitem(sys.modules, "mlx.core", core)
    monkeypatch.setitem(sys.modules, "mlx_vlm", vlm)
    monkeypatch.setitem(sys.modules, "mlx_vlm.generate", generation)
    tools = [{"type": "function", "function": {"name": "list_devices"}}]
    backend = MLXBackend("test-model", config=GenerationConfig(max_tokens=64))
    result = backend.decide(
        [{"role": "user", "content": "List devices"}], tools, time.monotonic() + 10
    )
    assert result.tool_calls[0].name == "list_devices"
    assert observed["template_kwargs"]["tools"] == tools
    assert observed["template_kwargs"]["enable_thinking"] is True
    assert observed["generation_kwargs"]["prompt"] == "rendered prompt"
    assert observed["generation_kwargs"]["enable_thinking"] is True
    assert observed["eos_ids"] == [151645]
    assert observed["synchronized"] is True
