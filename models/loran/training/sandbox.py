"""Small, resettable local operation sandbox for Loran lab episodes.

The sandbox exposes a narrow allowlist of file, scoped SQLite, and loopback
draft operations. It never runs shell commands or accepts arbitrary URLs or
SQL. Final expectations are checked by ``HostVerifier`` from host state, not
from a model-provided success claim.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import tempfile
import threading
import uuid
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Iterator, Mapping
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener
from urllib.parse import urlsplit


_LOOPBACK_HOST = "127.0.0.1"
_MAX_FILE_BYTES = 60_000
_MAX_HTTP_BODY_BYTES = 16_384
_LOCAL_HTTP_TIMEOUT_SECONDS = 15.0


class SandboxViolation(ValueError):
    """Raised when an operation is outside the declared local sandbox."""


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _canonical_json(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _normalize_allowlisted_path(raw_path: str) -> str:
    if not isinstance(raw_path, str) or not raw_path or "\\" in raw_path or "\x00" in raw_path or ":" in raw_path:
        raise SandboxViolation("path must be a relative POSIX path")
    candidate = PurePosixPath(raw_path)
    if candidate.is_absolute() or any(part in {"", ".", ".."} for part in candidate.parts):
        raise SandboxViolation("path must stay inside the episode workspace")
    normalized = candidate.as_posix()
    if normalized != raw_path:
        raise SandboxViolation("path must use its canonical relative form")
    return normalized


class LocalOperationSandbox:
    """An isolated episode with exact-path file access, scoped facts and drafts.

    ``allowed_files`` includes both seeded and initially absent files. Files
    absent from ``initial_files`` begin missing and may only be created when
    their exact path is allowlisted.
    """

    def __init__(
        self,
        allowed_files: Iterable[str],
        initial_files: Mapping[str, str] | None = None,
        initial_facts: Mapping[tuple[str, str], str] | None = None,
        environment_id: str | None = None,
    ) -> None:
        normalized = {_normalize_allowlisted_path(path) for path in allowed_files}
        if not normalized:
            raise ValueError("at least one allowlisted file is required")
        self.allowed_files = frozenset(normalized)
        self._initial_files: dict[str, str] = {}
        for path, content in (initial_files or {}).items():
            safe = _normalize_allowlisted_path(path)
            if safe not in self.allowed_files:
                raise SandboxViolation("initial file is not allowlisted")
            if not isinstance(content, str) or len(content.encode("utf-8")) > _MAX_FILE_BYTES:
                raise ValueError("initial file content must be bounded text")
            self._initial_files[safe] = content
        self._initial_facts: dict[tuple[str, str], str] = {}
        for key, value in (initial_facts or {}).items():
            if not isinstance(key, tuple) or len(key) != 2:
                raise ValueError("initial facts must use (owner, key) pairs")
            owner = self._validate_identity(key[0], "owner", 128)
            fact_key = self._validate_identity(key[1], "fact key", 128)
            self._initial_facts[(owner, fact_key)] = self._validate_value(value, "fact value", 40_000)

        self.environment_id = environment_id or f"episode-{uuid.uuid4().hex}"
        self._validate_identity(self.environment_id, "environment id", 128)
        self._lock = threading.RLock()
        self._closed = False
        self._temp = tempfile.TemporaryDirectory(prefix="loran-episode-")
        self.root = Path(self._temp.name).resolve()
        self.workspace = self.root / "workspace"
        self.db_path = self.root / "state.sqlite3"
        self.workspace.mkdir()
        self._initialize_database()

        sandbox = self

        class Handler(BaseHTTPRequestHandler):
            server_version = "LoranLocalSandbox/1"
            sys_version = ""

            def log_message(self, _format: str, *_args: Any) -> None:
                return

            def _json(self, status: int, value: dict[str, Any]) -> None:
                body = _canonical_json(value)
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                try:
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
                    return

            def do_GET(self) -> None:
                parsed = urlsplit(self.path)
                if parsed.query or parsed.fragment:
                    self._json(400, {"error": "query_not_supported"})
                    return
                if parsed.path == "/health":
                    self._json(200, {"status": "ok", "environment_id": sandbox.environment_id})
                    return
                prefix = "/drafts/"
                if parsed.path.startswith(prefix):
                    draft_id = parsed.path[len(prefix):]
                    if not _is_uuid_hex(draft_id):
                        self._json(404, {"error": "not_found"})
                        return
                    draft = sandbox._read_draft_row(draft_id)
                    if draft is None:
                        self._json(404, {"error": "not_found"})
                        return
                    self._json(200, draft)
                    return
                self._json(404, {"error": "not_found"})

            def do_POST(self) -> None:
                parsed = urlsplit(self.path)
                if parsed.path != "/drafts" or parsed.query or parsed.fragment:
                    self._json(404, {"error": "not_found"})
                    return
                raw_length = self.headers.get("Content-Length", "")
                try:
                    length = int(raw_length)
                except ValueError:
                    self._json(400, {"error": "invalid_content_length"})
                    return
                if length < 0 or length > _MAX_HTTP_BODY_BYTES:
                    self._json(413, {"error": "body_too_large"})
                    return
                try:
                    value = json.loads(self.rfile.read(length).decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    self._json(400, {"error": "invalid_json"})
                    return
                required = {"owner", "to", "text", "due", "send"}
                if not isinstance(value, dict) or set(value) != required:
                    self._json(400, {"error": "invalid_fields"})
                    return
                try:
                    owner = sandbox._validate_identity(value["owner"], "owner", 128)
                    recipient = sandbox._validate_value(value["to"], "recipient", 256)
                    text = sandbox._validate_value(value["text"], "draft text", 8_000)
                    due = sandbox._validate_value(value["due"], "draft due", 128)
                except (TypeError, ValueError):
                    self._json(400, {"error": "invalid_fields"})
                    return
                if value["send"] is not False:
                    self._json(403, {"error": "external_send_disabled"})
                    return
                with sandbox._lock:
                    if sandbox._closed:
                        self._json(503, {"error": "episode_closed"})
                        return
                    draft_id = uuid.uuid4().hex
                    with sandbox._connect() as connection:
                        connection.execute(
                            "INSERT INTO drafts(environment_id, draft_id, owner, recipient, body, due, sent) "
                            "VALUES (?, ?, ?, ?, ?, ?, 0)",
                            (sandbox.environment_id, draft_id, owner, recipient, text, due),
                        )
                    self._json(201, {"draft_id": draft_id, "sent": False})

            def do_PUT(self) -> None:
                self._json(405, {"error": "method_not_allowed"})

            def do_DELETE(self) -> None:
                self._json(405, {"error": "method_not_allowed"})

        self._httpd = ThreadingHTTPServer((_LOOPBACK_HOST, 0), Handler)
        self._httpd.daemon_threads = True
        self._httpd.block_on_close = False
        host, port = self._httpd.server_address[:2]
        if host != _LOOPBACK_HOST:
            self._temp.cleanup()
            raise RuntimeError("sandbox HTTP server did not bind to IPv4 loopback")
        self.loopback_url = f"http://{_LOOPBACK_HOST}:{port}"
        self._http_thread = threading.Thread(target=self._httpd.serve_forever, name="loran-sandbox-http", daemon=True)
        self._http_thread.start()
        self._opener = build_opener(ProxyHandler({}))
        self._initial_state_hash: str | None = None
        self.reset()

    @staticmethod
    def _validate_identity(value: Any, label: str, max_length: int) -> str:
        if not isinstance(value, str) or not value.strip() or len(value) > max_length:
            raise ValueError(f"{label} must be non-empty bounded text")
        return value

    @staticmethod
    def _validate_value(value: Any, label: str, max_length: int) -> str:
        if not isinstance(value, str) or len(value) > max_length:
            raise ValueError(f"{label} must be bounded text")
        return value

    def _initialize_database(self) -> None:
        with self._connect() as connection:
            connection.execute("PRAGMA journal_mode=DELETE")
            connection.execute(
                "CREATE TABLE facts ("
                "environment_id TEXT NOT NULL, owner TEXT NOT NULL, fact_key TEXT NOT NULL, value TEXT NOT NULL, "
                "PRIMARY KEY(environment_id, owner, fact_key))"
            )
            connection.execute(
                "CREATE TABLE drafts ("
                "environment_id TEXT NOT NULL, draft_id TEXT PRIMARY KEY, owner TEXT NOT NULL, "
                "recipient TEXT NOT NULL, body TEXT NOT NULL, due TEXT NOT NULL, sent INTEGER NOT NULL CHECK(sent=0))"
            )

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("sandbox episode is closed")

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.db_path, timeout=5.0)
        connection.row_factory = sqlite3.Row
        try:
            yield connection
            connection.commit()
        except BaseException:
            connection.rollback()
            raise
        finally:
            connection.close()

    def _path(self, raw_path: str) -> tuple[str, Path]:
        normalized = _normalize_allowlisted_path(raw_path)
        if normalized not in self.allowed_files:
            raise SandboxViolation("path is not in this episode's allowlist")
        workspace_root = self.workspace.resolve()
        candidate = self.workspace.joinpath(*PurePosixPath(normalized).parts)
        current = self.workspace
        for part in PurePosixPath(normalized).parts:
            current = current / part
            if current.is_symlink():
                raise SandboxViolation("symlink paths are not allowed")
        resolved = candidate.resolve(strict=False)
        if not resolved.is_relative_to(workspace_root):
            raise SandboxViolation("resolved path escaped the episode workspace")
        return normalized, candidate

    def read_file(self, path: str) -> str:
        """Read an exact allowlisted UTF-8 file; never reads outside the episode."""
        normalized, file_path = self._path(path)
        with self._lock:
            self._ensure_open()
            if not file_path.is_file():
                raise FileNotFoundError(normalized)
            return file_path.read_text(encoding="utf-8")

    def write_file(self, path: str, content: str) -> dict[str, Any]:
        """Write bounded text to one exact allowlisted file and return its hash."""
        normalized, file_path = self._path(path)
        if not isinstance(content, str) or len(content.encode("utf-8")) > _MAX_FILE_BYTES:
            raise ValueError("file content must be bounded text")
        with self._lock:
            self._ensure_open()
            file_path.parent.mkdir(parents=True, exist_ok=True)
            # Recheck after directory creation in case a parent was replaced.
            self._path(normalized)
            file_path.write_text(content, encoding="utf-8", newline="")
            return {"path": normalized, "sha256": sha256_text(content), "bytes": len(content.encode("utf-8"))}

    def put_fact(self, owner: str, key: str, value: str) -> None:
        """Store one bounded fact under the exact episode/owner/key scope."""
        owner = self._validate_identity(owner, "owner", 128)
        key = self._validate_identity(key, "fact key", 128)
        value = self._validate_value(value, "fact value", 40_000)
        with self._lock:
            self._ensure_open()
            with self._connect() as connection:
                connection.execute(
                    "INSERT INTO facts(environment_id, owner, fact_key, value) VALUES (?, ?, ?, ?) "
                    "ON CONFLICT(environment_id, owner, fact_key) DO UPDATE SET value=excluded.value",
                    (self.environment_id, owner, key, value),
                )

    def get_fact(self, owner: str, key: str) -> str | None:
        """Read a fact only for the requested owner and this episode."""
        owner = self._validate_identity(owner, "owner", 128)
        key = self._validate_identity(key, "fact key", 128)
        with self._lock:
            self._ensure_open()
            with self._connect() as connection:
                row = connection.execute(
                    "SELECT value FROM facts WHERE environment_id=? AND owner=? AND fact_key=?",
                    (self.environment_id, owner, key),
                ).fetchone()
            return None if row is None else str(row["value"])

    def create_draft(self, owner: str, to: str, text: str, due: str) -> dict[str, Any]:
        """Create a non-sending draft through the sandbox's loopback HTTP API."""
        payload = {"owner": owner, "to": to, "text": text, "due": due, "send": False}
        request = Request(
            self.loopback_url + "/drafts",
            data=_canonical_json(payload),
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            method="POST",
        )
        try:
            with self._opener.open(request, timeout=_LOCAL_HTTP_TIMEOUT_SECONDS) as response:
                result = json.loads(response.read(_MAX_HTTP_BODY_BYTES + 1).decode("utf-8"))
        except (HTTPError, URLError, TimeoutError, OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
            raise RuntimeError("sandbox loopback draft request failed") from error
        if not isinstance(result, dict) or not _is_uuid_hex(result.get("draft_id")) or result.get("sent") is not False:
            raise RuntimeError("sandbox loopback returned an invalid draft result")
        return {"draft_id": result["draft_id"], "sent": False}

    def inspect_draft(self, draft_id: str) -> dict[str, Any] | None:
        """Inspect one draft through the fixed loopback route."""
        if not _is_uuid_hex(draft_id):
            raise SandboxViolation("draft id is not valid")
        request = Request(self.loopback_url + f"/drafts/{draft_id}", headers={"Accept": "application/json"})
        try:
            with self._opener.open(request, timeout=_LOCAL_HTTP_TIMEOUT_SECONDS) as response:
                value = json.loads(response.read(_MAX_HTTP_BODY_BYTES + 1).decode("utf-8"))
        except HTTPError as error:
            if error.code == 404:
                return None
            raise RuntimeError("sandbox loopback draft inspection failed") from error
        except (URLError, TimeoutError, OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
            raise RuntimeError("sandbox loopback draft inspection failed") from error
        return value if isinstance(value, dict) else None

    def _read_draft_row(self, draft_id: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT draft_id, owner, recipient, body, due, sent FROM drafts "
                "WHERE environment_id=? AND draft_id=?",
                (self.environment_id, draft_id),
            ).fetchone()
        if row is None:
            return None
        return {
            "draft_id": str(row["draft_id"]),
            "owner": str(row["owner"]),
            "to": str(row["recipient"]),
            "text": str(row["body"]),
            "due": str(row["due"]),
            "send": bool(row["sent"]),
        }

    def _state_payload(self) -> dict[str, Any]:
        files: dict[str, Any] = {}
        actual_paths: set[str] = set()
        for item in self.workspace.rglob("*"):
            if item.is_symlink():
                raise SandboxViolation("symlink appeared in the episode workspace")
            if item.is_file():
                relative = item.relative_to(self.workspace).as_posix()
                if relative not in self.allowed_files:
                    raise SandboxViolation("unallowlisted file appeared in the episode workspace")
                actual_paths.add(relative)
        for relative in sorted(self.allowed_files):
            _safe, file_path = self._path(relative)
            exists = relative in actual_paths and file_path.is_file()
            files[relative] = {"exists": exists, "sha256": sha256_text(file_path.read_text(encoding="utf-8")) if exists else None}
        with self._connect() as connection:
            facts = [tuple(row) for row in connection.execute(
                "SELECT owner, fact_key, value FROM facts WHERE environment_id=? ORDER BY owner, fact_key",
                (self.environment_id,),
            ).fetchall()]
            drafts = [tuple(row) for row in connection.execute(
                "SELECT draft_id, owner, recipient, body, due, sent FROM drafts "
                "WHERE environment_id=? ORDER BY draft_id",
                (self.environment_id,),
            ).fetchall()]
        return {"files": files, "facts": facts, "drafts": drafts}

    def state_hash(self) -> str:
        """Hash the verified file and SQLite state without exposing its contents."""
        with self._lock:
            self._ensure_open()
            return hashlib.sha256(_canonical_json(self._state_payload())).hexdigest()

    def reset(self) -> dict[str, Any]:
        """Restore the initial file and SQLite snapshot, and prove the reset hash."""
        with self._lock:
            self._ensure_open()
            for relative in sorted(self.allowed_files):
                _safe, file_path = self._path(relative)
                if file_path.is_symlink() or file_path.is_file():
                    file_path.unlink()
                original = self._initial_files.get(relative)
                if original is not None:
                    file_path.parent.mkdir(parents=True, exist_ok=True)
                    file_path.write_text(original, encoding="utf-8", newline="")
            with self._connect() as connection:
                connection.execute("DELETE FROM facts WHERE environment_id=?", (self.environment_id,))
                connection.execute("DELETE FROM drafts WHERE environment_id=?", (self.environment_id,))
                for (owner, key), value in sorted(self._initial_facts.items()):
                    connection.execute(
                        "INSERT INTO facts(environment_id, owner, fact_key, value) VALUES (?, ?, ?, ?)",
                        (self.environment_id, owner, key, value),
                    )
            current_hash = hashlib.sha256(_canonical_json(self._state_payload())).hexdigest()
            if self._initial_state_hash is None:
                self._initial_state_hash = current_hash
            return {"state_hash": current_hash, "matches_initial": current_hash == self._initial_state_hash}

    @property
    def initial_state_hash(self) -> str:
        if self._initial_state_hash is None:
            raise RuntimeError("initial snapshot has not been established")
        return self._initial_state_hash

    @property
    def verifier(self) -> "HostVerifier":
        """Return a host-owned verifier; do not pass it to the model."""
        self._ensure_open()
        return HostVerifier(self)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._httpd.shutdown()
        self._httpd.server_close()
        self._http_thread.join(timeout=2.0)
        self._temp.cleanup()

    def __enter__(self) -> "LocalOperationSandbox":
        self._ensure_open()
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _traceback: Any) -> None:
        self.close()


def _is_uuid_hex(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 32 and all(char in "0123456789abcdef" for char in value)


class HostVerifier:
    """Independent read-only checks over the sandbox's actual host state."""

    def __init__(self, sandbox: LocalOperationSandbox) -> None:
        self._sandbox = sandbox

    def verify(self, expectations: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
        """Check a small fixed expectation language without SQL or command input.

        Supported types are ``file_equals``, ``file_contains``, ``file_sha256``,
        ``fact_equals`` and ``draft_equals``. Returned evidence contains no raw
        file, fact or draft text.
        """
        checks: list[dict[str, Any]] = []
        with self._sandbox._lock:
            self._sandbox._ensure_open()
            for index, expectation in enumerate(expectations):
                if not isinstance(expectation, Mapping):
                    raise ValueError("expectations must be objects")
                kind = expectation.get("type")
                passed = False
                evidence: dict[str, Any] = {}
                if kind in {"file_equals", "file_contains", "file_sha256"}:
                    path = expectation.get("path")
                    normalized, file_path = self._sandbox._path(path)
                    content = file_path.read_text(encoding="utf-8") if file_path.is_file() else None
                    evidence["path"] = normalized
                    if kind == "file_equals":
                        expected = expectation.get("content")
                        if not isinstance(expected, str):
                            raise ValueError("file_equals requires text content")
                        passed = content == expected
                    elif kind == "file_contains":
                        expected = expectation.get("text")
                        if not isinstance(expected, str):
                            raise ValueError("file_contains requires text")
                        passed = content is not None and expected in content
                    else:
                        expected = expectation.get("sha256")
                        if not isinstance(expected, str) or not re_full_sha256(expected):
                            raise ValueError("file_sha256 requires a lowercase SHA-256")
                        passed = content is not None and sha256_text(content) == expected
                    evidence["observed_sha256"] = sha256_text(content) if content is not None else None
                elif kind == "fact_equals":
                    owner = self._sandbox._validate_identity(expectation.get("owner"), "owner", 128)
                    key = self._sandbox._validate_identity(expectation.get("key"), "fact key", 128)
                    expected = self._sandbox._validate_value(expectation.get("value"), "expected fact", 40_000)
                    with self._sandbox._connect() as connection:
                        row = connection.execute(
                            "SELECT value FROM facts WHERE environment_id=? AND owner=? AND fact_key=?",
                            (self._sandbox.environment_id, owner, key),
                        ).fetchone()
                    observed = None if row is None else str(row["value"])
                    passed = observed == expected
                    evidence["owner"] = owner
                    evidence["key"] = key
                    evidence["observed_sha256"] = sha256_text(observed) if observed is not None else None
                elif kind == "draft_equals":
                    draft_id = expectation.get("draft_id")
                    if not _is_uuid_hex(draft_id):
                        raise ValueError("draft_equals requires a valid draft id")
                    expected = expectation.get("draft")
                    if not isinstance(expected, Mapping) or set(expected) != {"owner", "to", "text", "due", "send"}:
                        raise ValueError("draft_equals requires owner, to, text, due and send")
                    observed = self._sandbox._read_draft_row(draft_id)
                    observed_fields = None if observed is None else {
                        key: observed[key] for key in ("owner", "to", "text", "due", "send")
                    }
                    passed = observed_fields == dict(expected)
                    evidence["draft_id"] = draft_id
                    evidence["observed"] = observed is not None
                    evidence["observed_sha256"] = hashlib.sha256(_canonical_json(observed)).hexdigest() if observed is not None else None
                else:
                    raise ValueError("unsupported host verification expectation")
                checks.append({"index": index, "type": kind, "passed": passed, **evidence})
        return {"passed": bool(checks) and all(check["passed"] for check in checks), "checks": checks}


def re_full_sha256(value: str) -> bool:
    return len(value) == 64 and all(char in "0123456789abcdef" for char in value)
