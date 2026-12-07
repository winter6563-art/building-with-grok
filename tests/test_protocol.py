from grok_workbench.protocol import parse_role_output


def test_parses_fenced_json_and_quality() -> None:
    raw = """```json
    {"summary": "Found a gap.", "title": "Review", "body": "Missing a door host.",
     "tool_calls": [{"name": "web_search", "arguments": {"query": "seed library"}}],
     "quality": {"met": false, "blocking_gaps": ["door host"], "notes": ["fine otherwise"]}}
    ```"""
    parsed = parse_role_output(raw)
    assert parsed.parsed is True
    assert parsed.summary == "Found a gap."
    assert parsed.tool_calls[0].name == "web_search"
    assert parsed.tool_calls[0].arguments["query"] == "seed library"
    assert parsed.quality is not None
    assert parsed.quality.met is False
    assert parsed.quality.blocking_gaps == ["door host"]


def test_prose_fallback_and_bad_tool_arguments() -> None:
    prose = parse_role_output("This is not JSON.\nSecond line.")
    assert prose.parsed is False
    assert "not JSON" in prose.body
    assert prose.warnings

    parsed = parse_role_output(
        '{"summary": "x", "title": "T", "body": "B", "tool_calls": [{"name": "web_search", "arguments": "nope"}], "quality": "yes"}'
    )
    assert parsed.tool_calls == []
    assert parsed.quality is None
    assert any("arguments" in warning for warning in parsed.warnings)
    assert any("quality" in warning for warning in parsed.warnings)


def test_tool_call_limit() -> None:
    calls = [{"name": "web_search", "arguments": {"query": str(index)}} for index in range(8)]
    raw = (
        '{"summary": "s", "title": "t", "body": "b", "tool_calls": '
        + __import__("json").dumps(calls)
        + ', "quality": null}'
    )
    parsed = parse_role_output(raw)
    assert len(parsed.tool_calls) == 6
    assert any("limit" in warning for warning in parsed.warnings)
