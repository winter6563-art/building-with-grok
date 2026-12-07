from grok_workbench.backends import BackendModelClient
from grok_workbench.builtin_tools import official_registry
from grok_workbench.config import parse_team
from grok_workbench.orchestrator import run_team
from grok_workbench.workspace import Workspace

from grok_workbench.progress import StreamEvent

from tests.fakes import MemoryBackend, role_json


def _team(**overrides):
    payload = {
        "name": "kit",
        "model": "grok-4.7",
        "image_model": "grok-imagine-image-2.0",
        "max_rounds": 2,
        "max_tool_batches": 1,
        "quality_bar": {"role": "critic", "require_met": True, "max_blocking_gaps": 0},
        "roles": [
            {"id": "planner", "title": "Planner", "kind": "planner", "system": "Plan.", "tools": []},
            {
                "id": "researcher",
                "title": "Researcher",
                "kind": "researcher",
                "system": "Research.",
                "tools": ["web_search", "code_execution", "image_generation", "image_understanding"],
            },
            {"id": "critic", "title": "Critic", "kind": "critic", "system": "Critique.", "tools": ["web_search"]},
            {
                "id": "synthesizer",
                "title": "Synthesizer",
                "kind": "synthesizer",
                "final": True,
                "system": "Synthesize.",
                "tools": [],
            },
        ],
    }
    payload.update(overrides)
    return parse_team(payload)


def _backend_for_tools() -> MemoryBackend:
    backend = MemoryBackend()
    backend.by_tool["web_search"] = _search_result()
    backend.by_tool["code_execution"] = _code_result()
    backend.by_tool["image_understanding"] = _vision_result()
    return backend


def _search_result():
    from grok_workbench.backends import ChatResult

    return ChatResult(
        text="Richmond Grows describes a free seed lending library. Returning seed is encouraged, not fined.",
        citations=["https://www.richmondgrowsseeds.org/"],
        server_side_tool_usage={"SERVER_SIDE_TOOL_WEB_SEARCH": 1},
        tool_traces=[{"type": "web_search_tool", "name": "web_search", "arguments": "{}"}],
        response_id="search-1",
    )


def _code_result():
    from grok_workbench.backends import ChatResult

    return ChatResult(
        text="Swap block is 55 minutes. Marks: 0-20 setup, 20-35 arrival, 35-90 swap, 90-105 questions, 105-120 cleanup.",
        server_side_tool_usage={"SERVER_SIDE_TOOL_CODE_EXECUTION": 1},
        response_id="code-1",
    )


def _vision_result():
    from grok_workbench.backends import ChatResult

    return ChatResult(text="The title SEED SWAP is visible. No photographs of people.", response_id="vision-1")


def test_roles_read_each_other_and_tools_land_in_the_workspace(tmp_path) -> None:
    backend = _backend_for_tools()
    backend.role_scripts = {
        "planner": [role_json(summary="Split the goal.", title="Tasks", body="TASK-MARKER-17\nSchedule with code.")],
        "researcher": [
            role_json(
                summary="Need sources and a poster.",
                title="Draft request",
                body="Looking things up.",
                tool_calls=[
                    {"name": "web_search", "arguments": {"query": "Richmond Grows seed library how to borrow"}},
                    {
                        "name": "code_execution",
                        "arguments": {"task": "Split 120 minutes into setup 20, cleanup 15, arrival 15, questions 15."},
                    },
                    {
                        "name": "image_generation",
                        "arguments": {"prompt": "SEED SWAP poster, no people", "aspect_ratio": "3:4"},
                    },
                ],
            ),
            role_json(summary="Drafted from the notes.", title="Draft", body="Visitor brief from the notes."),
        ],
        "critic": [
            role_json(
                summary="Image not checked.",
                title="Review",
                body="CRITIC-GAP",
                quality={"met": False, "blocking_gaps": ["poster was not inspected"], "notes": []},
            )
        ],
        "synthesizer": [role_json(summary="Provisional kit.", title="Kit", body="Open items remain.")],
    }
    lines: list[str] = []
    record = run_team(
        _team(max_rounds=1),
        "Make a seed-swap kit.",
        model=BackendModelClient(backend),
        registry=official_registry(
            backend,
            chat_model="grok-4.7",
            image_model="grok-imagine-image-2.0",
            image_resolution="1k",
            temperature=0.2,
            reasoning_effort="low",
        ),
        workspace=Workspace(tmp_path),
        sink=lines.append,
    )
    assert [turn.role_id for turn in record.rounds[0]] == ["planner", "researcher", "critic", "synthesizer"]
    researcher_prompts = backend.role_prompts("researcher")
    assert "TASK-MARKER-17" in researcher_prompts[0]
    critic_prompt = backend.role_prompts("critic")[0]
    assert "https://www.richmondgrowsseeds.org/" in critic_prompt
    assert "55 minutes" in critic_prompt
    assert any(artifact.kind == "image" for artifact in record.artifacts)
    image_call = backend.images[0]
    assert image_call.aspect_ratio == "3:4"
    assert image_call.resolution == "1k"
    assert image_call.model == "grok-imagine-image-2.0"
    search_calls = [chat for chat in backend.chats if chat.server_tools == ("web_search",)]
    assert search_calls and search_calls[0].tool_options["web_search"]["allowed_domains"] is None
    code_calls = [chat for chat in backend.chats if "code_execution" in chat.server_tools]
    assert code_calls
    assert record.deliverable_artifact_id == "r1-synthesizer"
    assert record.stop_reason == "max_rounds"
    assert any("planner" in line for line in lines)


def test_later_tool_in_the_same_batch_sees_the_new_image(tmp_path) -> None:
    backend = _backend_for_tools()
    backend.role_scripts = {
        "maker": [
            role_json(
                summary="Draw then look.",
                tool_calls=[
                    {"name": "image_generation", "arguments": {"prompt": "Poster concept"}},
                    {
                        "name": "image_understanding",
                        "arguments": {"artifact_id": "latest", "question": "Is any title visible?"},
                    },
                ],
            ),
            role_json(summary="Checked the image.", body="The title check is in the notes."),
        ]
    }
    team = parse_team(
        {
            "name": "vision",
            "max_rounds": 1,
            "roles": [
                {
                    "id": "maker",
                    "kind": "custom",
                    "final": True,
                    "system": "Make.",
                    "tools": ["image_generation", "image_understanding"],
                }
            ],
        }
    )
    record = run_team(
        team,
        "Make and check a poster.",
        model=BackendModelClient(backend),
        registry=official_registry(
            backend,
            chat_model="grok-4.7",
            image_model="grok-imagine-image-2.0",
            image_resolution=None,
            temperature=None,
            reasoning_effort=None,
        ),
        workspace=Workspace(tmp_path),
    )
    vision_calls = [chat for chat in backend.chats if chat.images]
    assert len(vision_calls) == 1
    assert vision_calls[0].images[0].image_url.startswith("data:image/png;base64,")
    assert "Is any title visible?" in vision_calls[0].user
    assert record.quality_bar_met is False
    assert record.stop_reason == "max_rounds"
    image = next(artifact for artifact in record.artifacts if artifact.kind == "image")
    assert (tmp_path / image.path).read_bytes().startswith(b"\x89PNG")


def test_disallowed_and_unknown_tools_do_not_call_the_backend(tmp_path) -> None:
    backend = _backend_for_tools()
    backend.role_scripts = {
        "drafter": [
            role_json(
                summary="Asked for a picture anyway.",
                tool_calls=[
                    {"name": "image_generation", "arguments": {"prompt": "nope"}},
                    {"name": "post_to_x", "arguments": {"text": "nope"}},
                ],
            ),
            role_json(summary="Wrote without tools.", body="Plain page."),
        ]
    }
    team = parse_team(
        {
            "name": "desk",
            "max_rounds": 1,
            "roles": [{"id": "drafter", "kind": "custom", "final": True, "system": "Draft.", "tools": []}],
        }
    )
    record = run_team(
        team,
        "Write a page.",
        model=BackendModelClient(backend),
        registry=official_registry(
            backend,
            chat_model="grok-4.7",
            image_model="grok-imagine-image-2.0",
            image_resolution=None,
            temperature=0.2,
            reasoning_effort="low",
        ),
        workspace=Workspace(tmp_path),
    )
    assert backend.images == []
    turn = record.rounds[0][0]
    assert [call.ok for call in turn.tool_calls] == [False, False]
    assert "not allowed" in (turn.tool_calls[0].error or "")
    assert "Unknown tool" in (turn.tool_calls[1].error or "")


def test_failed_image_call_is_a_tool_error_and_the_role_still_finishes(tmp_path) -> None:
    backend = _backend_for_tools()
    backend.fail_image = True
    backend.role_scripts = {
        "maker": [
            role_json(
                summary="Try a poster.",
                tool_calls=[{"name": "image_generation", "arguments": {"prompt": "Poster"}}],
            ),
            role_json(summary="Could not draw.", body="No image this round."),
        ]
    }
    team = parse_team(
        {
            "name": "draw",
            "max_rounds": 1,
            "roles": [
                {"id": "maker", "kind": "custom", "system": "Draw.", "tools": ["image_generation"], "final": True}
            ],
        }
    )
    record = run_team(
        team,
        "Draw.",
        model=BackendModelClient(backend),
        registry=official_registry(
            backend,
            chat_model="grok-4.7",
            image_model="grok-imagine-image-2.0",
            image_resolution=None,
            temperature=0.2,
            reasoning_effort="low",
        ),
        workspace=Workspace(tmp_path),
    )
    assert record.rounds[0][0].tool_calls[0].ok is False
    assert "image backend failed" in (record.rounds[0][0].tool_calls[0].error or "")
    assert record.deliverable_artifact_id == "r1-maker"


def test_extra_tool_batch_is_ignored_and_missing_usage_warns(tmp_path) -> None:
    from grok_workbench.backends import ChatResult

    backend = MemoryBackend()
    backend.by_tool["web_search"] = ChatResult(text="No usage reported.", citations=[], server_side_tool_usage={})
    backend.role_scripts = {
        "researcher": [
            role_json(
                summary="Search.",
                tool_calls=[{"name": "web_search", "arguments": {"query": "seed swap labeling"}}],
            ),
            role_json(
                summary="Wanted another search.",
                body="Draft.",
                tool_calls=[{"name": "web_search", "arguments": {"query": "again"}}],
            ),
        ]
    }
    team = parse_team(
        {
            "name": "once",
            "max_rounds": 1,
            "max_tool_batches": 1,
            "roles": [
                {"id": "researcher", "kind": "researcher", "system": "Research.", "tools": ["web_search"], "final": True}
            ],
        }
    )
    record = run_team(
        team,
        "Label packets.",
        model=BackendModelClient(backend),
        registry=official_registry(
            backend,
            chat_model="grok-4.7",
            image_model="grok-imagine-image-2.0",
            image_resolution=None,
            temperature=0.2,
            reasoning_effort="low",
        ),
        workspace=Workspace(tmp_path),
    )
    search_chats = [chat for chat in backend.chats if chat.server_tools == ("web_search",)]
    assert len(search_chats) == 1
    turn = record.rounds[0][0]
    assert any("batch limit" in warning for warning in turn.warnings)
    assert any("SERVER_SIDE_TOOL_WEB_SEARCH" in warning for warning in turn.tool_calls[0].warnings)


def test_model_error_keeps_finished_turns_and_tool_results(tmp_path) -> None:
    backend = _backend_for_tools()
    backend.fail_on_purpose.add("role:researcher:r1:revise")
    backend.role_scripts = {
        "planner": [role_json(summary="Planned.", body="PLAN-MARKER")],
        "researcher": [
            role_json(
                summary="Need a search.",
                tool_calls=[{"name": "web_search", "arguments": {"query": "seed labels"}}],
            )
        ],
        "critic": [role_json(summary="Should not run.", body="NO")],
        "synthesizer": [role_json(summary="Should not run.", body="NO")],
    }
    record = run_team(
        _team(max_rounds=2),
        "Make a kit.",
        model=BackendModelClient(backend),
        registry=official_registry(
            backend,
            chat_model="grok-4.7",
            image_model="grok-imagine-image-2.0",
            image_resolution=None,
            temperature=0.2,
            reasoning_effort="low",
        ),
        workspace=Workspace(tmp_path),
    )
    assert record.stop_reason == "model_error"
    assert record.quality_bar_met is False
    assert record.deliverable_artifact_id is None
    assert [turn.role_id for turn in record.rounds[0]] == ["planner", "researcher"]
    researcher = record.rounds[0][1]
    assert researcher.tool_calls[0].ok is True
    assert researcher.error is not None
    assert "UNAUTHENTICATED" in researcher.error
    assert "PLAN-MARKER" in (tmp_path / "docs" / "r1-planner.md").read_text(encoding="utf-8")
    assert (tmp_path / "docs" / "r1-critic.md").exists() is False


def test_a_role_turn_streams_before_the_saved_summary(tmp_path) -> None:
    backend = MemoryBackend()
    backend.role_events = [
        StreamEvent("reasoning", "check the goal"),
        StreamEvent("content", '{"summary":'),
        StreamEvent("content", '"streamed"}'),
    ]
    backend.role_scripts = {"maker": [role_json(summary="SAVED-SUMMARY", body="The saved body.")]}
    team = parse_team(
        {
            "name": "stream",
            "max_rounds": 1,
            "roles": [{"id": "maker", "kind": "custom", "final": True, "system": "Write.", "tools": []}],
        }
    )
    lines: list[str] = []
    raw: list[str] = []
    record = run_team(
        team,
        "Show progress.",
        model=BackendModelClient(backend),
        registry=official_registry(
            backend,
            chat_model="grok-4.7",
            image_model="grok-imagine-image-2.0",
            image_resolution=None,
            temperature=0.2,
            reasoning_effort="low",
        ),
        workspace=Workspace(tmp_path),
        sink=lines.append,
        stream=raw.append,
    )
    text = "\n".join(lines)
    assert text.index("maker draft…") < text.index("thinking…") < text.index("SAVED-SUMMARY")
    assert "".join(raw) == '{"summary":"streamed"}\n'
    assert record.rounds[0][0].summary == "SAVED-SUMMARY"
    assert "The saved body." in (tmp_path / "docs" / "r1-maker.md").read_text(encoding="utf-8")
    assert "streamed" not in (tmp_path / "docs" / "r1-maker.md").read_text(encoding="utf-8")


def test_image_progress_is_visible_during_the_role_turn(tmp_path) -> None:
    backend = _backend_for_tools()
    backend.role_scripts = {
        "maker": [
            role_json(
                summary="Draw.",
                tool_calls=[{"name": "image_generation", "arguments": {"prompt": "Poster"}}],
            ),
            role_json(summary="IMAGE-DONE", body="Poster is in the workspace."),
        ]
    }
    team = parse_team(
        {
            "name": "draw",
            "max_rounds": 1,
            "roles": [
                {"id": "maker", "kind": "custom", "final": True, "system": "Draw.", "tools": ["image_generation"]}
            ],
        }
    )
    lines: list[str] = []
    run_team(
        team,
        "Draw a poster.",
        model=BackendModelClient(backend),
        registry=official_registry(
            backend,
            chat_model="grok-4.7",
            image_model="grok-imagine-image-2.0",
            image_resolution=None,
            temperature=0.2,
            reasoning_effort="low",
        ),
        workspace=Workspace(tmp_path),
        sink=lines.append,
    )
    text = "\n".join(lines)
    assert text.index("generating image") < text.index("image ready") < text.index("IMAGE-DONE")


def test_tool_argument_validation_does_not_call_out(tmp_path) -> None:
    backend = MemoryBackend()
    backend.role_scripts = {
        "researcher": [
            role_json(
                summary="Bad search.",
                tool_calls=[
                    {
                        "name": "web_search",
                        "arguments": {
                            "query": "seeds",
                            "allowed_domains": ["a.example", "b.example", "c.example", "d.example", "e.example", "f.example"],
                        },
                    }
                ],
            ),
            role_json(summary="Stopped.", body="No search."),
        ]
    }
    team = parse_team(
        {
            "name": "limits",
            "max_rounds": 1,
            "roles": [
                {"id": "researcher", "kind": "researcher", "system": "Research.", "tools": ["web_search"], "final": True}
            ],
        }
    )
    record = run_team(
        team,
        "Search.",
        model=BackendModelClient(backend),
        registry=official_registry(
            backend,
            chat_model="grok-4.7",
            image_model="grok-imagine-image-2.0",
            image_resolution=None,
            temperature=0.2,
            reasoning_effort="low",
        ),
        workspace=Workspace(tmp_path),
    )
    assert not any(chat.server_tools for chat in backend.chats)
    assert record.rounds[0][0].tool_calls[0].ok is False
    assert "at most 5" in (record.rounds[0][0].tool_calls[0].error or "")
