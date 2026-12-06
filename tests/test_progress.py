from grok_workbench.progress import StreamEvent, TurnProgress


def test_progress_shows_thinking_once_and_streams_content() -> None:
    lines: list[str] = []
    raw: list[str] = []
    progress = TurnProgress(lines.append, raw.append)
    progress(StreamEvent("start", "researcher draft"))
    progress(StreamEvent("reasoning", "first"))
    progress(StreamEvent("reasoning", "more"))
    progress(StreamEvent("content", '{"summary":'))
    progress(StreamEvent("content", '"ok"}'))
    progress(StreamEvent("start", "researcher revise"))
    progress.finish()

    assert lines == ["  researcher draft…", "  thinking…", "  researcher revise…"]
    assert "".join(raw) == '{"summary":"ok"}\n'
    assert lines.index("  researcher draft…") < lines.index("  thinking…")


def test_progress_dedupes_tools_and_falls_back_without_a_stream() -> None:
    lines: list[str] = []
    progress = TurnProgress(lines.append, None)
    progress(StreamEvent("start", "web search"))
    progress(StreamEvent("tool", "web_search"))
    progress(StreamEvent("tool", "web_search"))
    progress(StreamEvent("content", "a sourced brief"))
    progress(StreamEvent("status", "generating image"))
    progress.finish()
    assert lines == [
        "  web search…",
        "  server tool web_search",
        "  writing…",
        "  generating image",
    ]
