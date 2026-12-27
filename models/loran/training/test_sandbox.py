from __future__ import annotations

import json
from urllib.error import HTTPError
from urllib.request import Request, build_opener, ProxyHandler

import pytest

from models.loran.training.sandbox import LocalOperationSandbox, SandboxViolation


def new_sandbox() -> LocalOperationSandbox:
    return LocalOperationSandbox(
        allowed_files={"src/config.py", "src/generated.py", "src/link.txt"},
        initial_files={"src/config.py": "mode = 'safe'\n"},
        initial_facts={("owner-a", "project"): "orbit"},
        environment_id="sandbox-test",
    )


def test_reset_restores_file_sqlite_and_loopback_state() -> None:
    with new_sandbox() as sandbox:
        original_hash = sandbox.initial_state_hash
        sandbox.write_file("src/generated.py", "VALUE = 42\n")
        sandbox.put_fact("owner-a", "private", "first episode")
        draft = sandbox.create_draft("owner-a", "QA", "A compilação passou", "tomorrow")
        assert sandbox.inspect_draft(draft["draft_id"]) == {
            "draft_id": draft["draft_id"],
            "owner": "owner-a",
            "to": "QA",
            "text": "A compilação passou",
            "due": "tomorrow",
            "send": False,
        }
        assert sandbox.state_hash() != original_hash

        reset = sandbox.reset()
        assert reset == {"state_hash": original_hash, "matches_initial": True}
        assert sandbox.read_file("src/config.py") == "mode = 'safe'\n"
        assert sandbox.get_fact("owner-a", "project") == "orbit"
        assert sandbox.get_fact("owner-a", "private") is None
        assert sandbox.inspect_draft(draft["draft_id"]) is None


def test_episodes_are_isolated_in_files_sqlite_and_http_state() -> None:
    with new_sandbox() as first, new_sandbox() as second:
        first.write_file("src/generated.py", "SECRET = 'episode one'\n")
        first.put_fact("owner-a", "memo", "episode one")
        draft = first.create_draft("owner-a", "QA", "only first", "tomorrow")

        assert second.read_file("src/config.py") == "mode = 'safe'\n"
        with pytest.raises(FileNotFoundError):
            second.read_file("src/generated.py")
        assert second.get_fact("owner-a", "memo") is None
        assert second.inspect_draft(draft["draft_id"]) is None
        assert first.environment_id == second.environment_id
        assert first.db_path != second.db_path


@pytest.mark.parametrize(
    "path",
    ["../secret.txt", "src/../config.py", r"C:\Users\Example\config.json"],
)
def test_file_operations_reject_noncanonical_or_unallowlisted_paths(path: str) -> None:
    with new_sandbox() as sandbox:
        with pytest.raises(SandboxViolation):
            sandbox.read_file(path)
        with pytest.raises(SandboxViolation):
            sandbox.write_file(path, "not allowed")


def test_symlink_in_allowlisted_path_is_rejected(tmp_path) -> None:
    outside = tmp_path / "outside.txt"
    outside.write_text("must not be read", encoding="utf-8")
    with new_sandbox() as sandbox:
        link = sandbox.workspace / "src" / "link.txt"
        link.parent.mkdir(parents=True, exist_ok=True)
        try:
            link.symlink_to(outside)
        except (OSError, NotImplementedError):
            pytest.skip("symlink creation is unavailable on this Windows host")
        with pytest.raises(SandboxViolation):
            sandbox.read_file("src/link.txt")
        with pytest.raises(SandboxViolation):
            sandbox.write_file("src/link.txt", "overwrite")


def test_loopback_draft_cannot_send_and_has_no_arbitrary_url_surface() -> None:
    with new_sandbox() as sandbox:
        assert sandbox.loopback_url.startswith("http://127.0.0.1:")
        opener = build_opener(ProxyHandler({}))
        request = Request(
            sandbox.loopback_url + "/drafts",
            data=json.dumps({
                "owner": "owner-a",
                "to": "QA",
                "text": "do not send",
                "due": "tomorrow",
                "send": True,
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(HTTPError) as error:
            opener.open(request, timeout=2.0)
        assert error.value.code == 403
        with sandbox._connect() as connection:
            row = connection.execute("SELECT COUNT(*) AS n FROM drafts").fetchone()
        assert row["n"] == 0


def test_host_verifier_checks_persisted_host_state_independently() -> None:
    with new_sandbox() as sandbox:
        write = sandbox.write_file("src/generated.py", "VALUE = 42\n")
        sandbox.put_fact("owner-a", "result", "verified")
        draft = sandbox.create_draft("owner-a", "QA", "A compilação passou", "tomorrow")
        # This check reads the host file/SQLite rows directly, not the model's
        # action result or its note that the work succeeded.
        verification = sandbox.verifier.verify([
            {"type": "file_sha256", "path": "src/generated.py", "sha256": write["sha256"]},
            {"type": "fact_equals", "owner": "owner-a", "key": "result", "value": "verified"},
            {
                "type": "draft_equals",
                "draft_id": draft["draft_id"],
                "draft": {
                    "owner": "owner-a",
                    "to": "QA",
                    "text": "A compilação passou",
                    "due": "tomorrow",
                    "send": False,
                },
            },
        ])
        assert verification["passed"] is True
        assert [item["type"] for item in verification["checks"]] == [
            "file_sha256", "fact_equals", "draft_equals",
        ]
        assert all("text" not in item and "value" not in item for item in verification["checks"])

        failed = sandbox.verifier.verify([
            {"type": "file_contains", "path": "src/generated.py", "text": "VALUE = 0"},
        ])
        assert failed["passed"] is False


def test_fact_scope_is_owner_and_episode_specific() -> None:
    with new_sandbox() as sandbox:
        sandbox.put_fact("owner-a", "same-key", "private-a")
        sandbox.put_fact("owner-b", "same-key", "private-b")
        assert sandbox.get_fact("owner-a", "same-key") == "private-a"
        assert sandbox.get_fact("owner-b", "same-key") == "private-b"
        check = sandbox.verifier.verify([
            {"type": "fact_equals", "owner": "owner-a", "key": "same-key", "value": "private-a"},
            {"type": "fact_equals", "owner": "owner-b", "key": "same-key", "value": "private-b"},
        ])
        assert check["passed"] is True
