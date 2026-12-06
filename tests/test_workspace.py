from grok_workbench.workspace import Workspace


def test_handoff_lists_prior_artifact_and_image(tmp_path) -> None:
    workspace = Workspace(tmp_path)
    document = workspace.write_document(
        role_id="planner",
        round_index=1,
        title="Tasks",
        body="TASK-MARKER-17\nDo the schedule with code.",
        stem_parts=("r1", "planner"),
    )
    image = workspace.write_image(
        role_id="researcher",
        round_index=1,
        title="Poster",
        data=b"\x89PNG\r\n\x1a\nfake",
        mime_type="image/png",
        stem_parts=("r1", "researcher", "image_generation"),
        metadata={"prompt": "SEED SWAP poster"},
    )
    rendered = workspace.render_for_prompt()
    assert document.id == "r1-planner"
    assert image.id == "r1-researcher-image-generation"
    assert "TASK-MARKER-17" in rendered
    assert f"workspace/{image.path}" in rendered
    assert "SEED SWAP poster" in rendered
    assert workspace.latest("image").id == image.id
    assert workspace.read_bytes(image.id).startswith(b"\x89PNG")
    assert (tmp_path / document.path).read_text(encoding="utf-8").startswith("TASK-MARKER-17")


def test_ids_are_unique_and_long_text_is_truncated_in_the_prompt(tmp_path) -> None:
    workspace = Workspace(tmp_path)
    first = workspace.write_note(
        role_id="researcher",
        round_index=1,
        title="Search",
        body="one",
        stem_parts=("r1", "researcher", "web_search"),
    )
    second = workspace.write_note(
        role_id="researcher",
        round_index=1,
        title="Search again",
        body="two",
        stem_parts=("r1", "researcher", "web_search"),
    )
    assert first.id != second.id
    workspace.write_document(
        role_id="researcher",
        round_index=1,
        title="Draft",
        body="A" * 9000,
        stem_parts=("r1", "researcher"),
    )
    rendered = workspace.render_for_prompt()
    assert "[truncated]" in rendered
    assert "A" * 9000 not in rendered
