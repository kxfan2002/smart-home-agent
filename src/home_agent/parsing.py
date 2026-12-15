from __future__ import annotations

import json
import re
from typing import Any

from home_agent.types import Decision, ToolCall


class ParseError(ValueError):
    pass


def _call(row: dict[str, Any]) -> ToolCall:
    if not isinstance(row, dict):
        raise ParseError("Tool call must be an object")
    function = row.get("function", row)
    if not isinstance(function, dict):
        raise ParseError("Tool function must be an object")
    name = function.get("name")
    arguments = function.get("arguments", {})
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError as error:
            raise ParseError("Tool arguments are not valid JSON") from error
    if not isinstance(name, str) or not name.strip() or not isinstance(arguments, dict):
        raise ParseError("Tool call requires a name and an arguments object")
    call_id = row.get("id")
    if call_id is not None and (not isinstance(call_id, str) or not call_id):
        raise ParseError("Tool call ID must be a nonempty string")
    return ToolCall(name, arguments, call_id) if call_id else ToolCall(name, arguments)


def parse_openai_message(message: dict[str, Any], tools: list[dict] | None = None) -> Decision:
    content = message.get("content") or ""
    if not isinstance(content, str):
        raise ParseError("Expected a text assistant response")
    if message.get("tool_calls"):
        calls = message["tool_calls"]
        if not isinstance(calls, list):
            raise ParseError("tool_calls must be a list")
        return Decision(content, tuple(_call(row) for row in calls))
    return parse_model_text(content, tools)


def _xml_value(value: str, schema: dict[str, Any]) -> Any:
    string_field = schema.get("type") == "string" or (
        bool(schema.get("enum")) and all(isinstance(item, str) for item in schema["enum"])
    )
    if string_field:
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return value
        return parsed if isinstance(parsed, str) else value
    # Qwen's native template stringifies scalar Python values, including these literals.
    if value in {"True", "False", "None"}:
        return {"True": True, "False": False, "None": None}[value]
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return value


def _parse_xml_function(body: str, tools: list[dict] | None = None) -> ToolCall:
    function = re.fullmatch(r"\s*<function=([\w.-]+)>\s*(.*?)\s*</function>\s*", body, re.S)
    if not function:
        raise ParseError("Malformed Qwen XML tool call")
    parameters = function.group(2)
    schema = next(
        (
            tool["function"]["parameters"]
            for tool in tools or []
            if tool.get("function", {}).get("name") == function.group(1)
        ),
        {},
    )
    arguments: dict[str, Any] = {}
    pattern = r"<parameter=([\w.-]+)>\s*(.*?)\s*</parameter>"
    if re.sub(pattern, "", parameters, flags=re.S).strip():
        raise ParseError("Unrecognized content in Qwen tool parameters")
    for match in re.finditer(pattern, parameters, re.S):
        name, value = match.groups()
        if name in arguments:
            raise ParseError(f"Duplicate parameter: {name}")
        arguments[name] = _xml_value(value, schema.get("properties", {}).get(name, {}))
    return ToolCall(function.group(1), arguments)


def parse_model_text(text: str, tools: list[dict] | None = None) -> Decision:
    # A prompt can already contain the opening <think>; discard through its closing tag.
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    elif "<think>" in text:
        raise ParseError("Generation ended inside a thinking block")
    text = text.strip()
    bodies = re.findall(r"<tool_call>(.*?)</tool_call>", text, re.S)
    residual = re.sub(r"<tool_call>.*?</tool_call>", "", text, flags=re.S).strip()
    if "<tool_call" in residual or "</tool_call>" in residual:
        raise ParseError("Incomplete tool call")
    calls = []
    for body in bodies:
        if body.lstrip().startswith("<function="):
            calls.append(_parse_xml_function(body, tools))
        else:
            try:
                calls.append(_call(json.loads(body)))
            except json.JSONDecodeError as error:
                raise ParseError("Malformed JSON tool call") from error
    if calls:
        return Decision(residual, tuple(calls))
    if text.startswith("{"):
        try:
            row = json.loads(text)
        except json.JSONDecodeError:
            row = None
        if isinstance(row, dict):
            if "tool_calls" in row:
                return parse_openai_message(row, tools)
            if "name" in row and "arguments" in row:
                return Decision(tool_calls=(_call(row),))
    if not text:
        raise ParseError("Model returned no final text or tool calls")
    return Decision(content=text)
