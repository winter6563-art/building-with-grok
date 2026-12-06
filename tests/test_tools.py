from grok_workbench.builtin_tools import XSearchTool, official_registry
from grok_workbench.config import parse_team
from grok_workbench.protocol import ToolCall
from grok_workbench.workspace import Workspace

from tests.fakes import MemoryBackend
from grok_workbench.backends import ChatResult


def _registry(backend: MemoryBackend):
    return official_registry(
        backend,
        chat_model="grok-test",
        image_model="grok-imagine-image-2.0",
        image_resolution=None,
        temperature=0.0,
        reasoning_effort="low",
    )


def _role():
    team = parse_team(
        {
            "name": "tools",
            "roles": [
                {
                    "id": "researcher",
                    "kind": "researcher",
                    "system": "Research.",
                    "tools": ["web_search", "x_search", "code_execution", "image_generation", "image_understanding"],
                }
            ],
        }
    )
    return team.role("researcher")


def test_web_search_dispatch_writes_a_note_and_passes_official_options(tmp_path) -> None:
    backend = MemoryBackend()
    backend.by_tool["web_search"] = ChatResult(
        text="A seed library lends seed and asks for labels.",
        citations=["https://www.richmondgrowsseeds.org/borrow-seeds.html"],
        server_side_tool_usage={"SERVER_SIDE_TOOL_WEB_SEARCH": 2},
    )
    workspace = Workspace(tmp_path)
    result = _registry(backend).dispatch(
        ToolCall(
            "web_search",
            {
                "query": "how to label borrowed seed",
                "allowed_domains": ["RichmondGrowsSeeds.org"],
                "enable_image_understanding": True,
                "user_location_country": "us",
            },
        ),
        role=_role(),
        workspace=workspace,
        round_index=1,
    )
    assert result.ok
    assert result.api == "xai_sdk.tools.web_search"
    assert result.citations == ["https://www.richmondgrowsseeds.org/borrow-seeds.html"]
    request = backend.chats[0]
    assert request.server_tools == ("web_search",)
    assert request.max_turns == 6
    options = request.tool_options["web_search"]
    assert options["allowed_domains"] == ["richmondgrowsseeds.org"]
    assert options["enable_image_understanding"] is True
    assert options["user_location_country"] == "US"
    note = workspace.get(result.artifact_ids[0])
    assert note is not None and note.kind == "note"
    assert "borrow-seeds" in workspace.read_text(note.id)


def test_x_search_and_code_execution_dispatch(tmp_path) -> None:
    backend = MemoryBackend()
    backend.by_tool["x_search"] = ChatResult(
        text="Posts mention a weekend swap.",
        citations=["https://x.com/example/status/1"],
        server_side_tool_usage={"SERVER_SIDE_TOOL_X_SEARCH": 1},
    )
    backend.by_tool["code_execution"] = ChatResult(
        text="55",
        server_side_tool_usage={"SERVER_SIDE_TOOL_CODE_EXECUTION": 1},
    )
    registry = _registry(backend)
    role = _role()
    workspace = Workspace(tmp_path)
    searched = registry.dispatch(
        ToolCall(
            "x_search",
            {
                "query": "seed swap",
                "allowed_handles": ["@RichmondGrows"],
                "from_date": "2026-01-01",
                "to_date": "2026-12-01",
            },
        ),
        role=role,
        workspace=workspace,
        round_index=1,
    )
    computed = registry.dispatch(
        ToolCall("code_execution", {"task": "120 - 20 - 15 - 15 - 15"}),
        role=role,
        workspace=workspace,
        round_index=1,
    )
    assert searched.ok and computed.ok
    assert searched.api == "xai_sdk.tools.x_search"
    assert computed.api == "xai_sdk.tools.code_execution"
    x_request = next(chat for chat in backend.chats if chat.server_tools == ("x_search",))
    assert x_request.tool_options["x_search"]["allowed_handles"] == ["RichmondGrows"]
    assert x_request.tool_options["x_search"]["from_date"] == "2026-01-01"
    code_request = next(chat for chat in backend.chats if chat.server_tools == ("code_execution",))
    assert "120 - 20" in code_request.user
    assert XSearchTool(backend, model="grok-test", temperature=0, reasoning_effort="low").name == "x_search"


def test_mutually_exclusive_filters_are_rejected_locally(tmp_path) -> None:
    backend = MemoryBackend()
    registry = _registry(backend)
    role = _role()
    workspace = Workspace(tmp_path)
    result = registry.dispatch(
        ToolCall(
            "web_search",
            {"query": "seeds", "allowed_domains": ["a.example"], "excluded_domains": ["b.example"]},
        ),
        role=role,
        workspace=workspace,
        round_index=1,
    )
    assert result.ok is False
    assert "cannot be set together" in (result.error or "")
    assert backend.chats == []


def test_image_understanding_rejects_a_non_image_artifact(tmp_path) -> None:
    backend = MemoryBackend()
    workspace = Workspace(tmp_path)
    note = workspace.write_note(
        role_id="researcher",
        round_index=1,
        title="Note",
        body="text",
        stem_parts=("r1", "researcher", "web_search"),
    )
    result = _registry(backend).dispatch(
        ToolCall(
            "image_understanding",
            {"artifact_id": note.id, "question": "What is in this?"},
        ),
        role=_role(),
        workspace=workspace,
        round_index=1,
    )
    assert result.ok is False
    assert "not an image" in (result.error or "")
    assert backend.chats == []
