from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from .config import Settings


logger = logging.getLogger("brain.services.api.runtime")
_ID_PATTERN = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")
_EFFORT_LEVELS = {"low", "medium", "high", "extra", "max"}
_PRIORITIES = {"high": 0, "normal": 1, "low": 2}
_END = object()


@dataclass(order=True)
class QueuedRequest:
    priority_rank: int
    sequence: int
    payload: dict[str, Any] = field(compare=False)
    owner_id: str = field(compare=False)
    request_id: str = field(compare=False)
    events: asyncio.Queue[dict[str, Any] | object] = field(compare=False)
    result: asyncio.Future[dict[str, Any]] = field(compare=False)
    queued_at: float = field(compare=False)


class RuntimeService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._queue: asyncio.PriorityQueue[QueuedRequest] = asyncio.PriorityQueue(
            maxsize=settings.queue_capacity
        )
        self._workers: list[asyncio.Task[None]] = []
        self._sequence = 0
        self._active = 0
        self._accepted = 0
        self._completed = 0
        self._failed = 0

    async def start(self) -> None:
        self._workers = [
            asyncio.create_task(self._worker(index), name=f"brain-inference-{index}")
            for index in range(self.settings.worker_count)
        ]

    async def stop(self) -> None:
        for _ in self._workers:
            await self._queue.put(
                QueuedRequest(
                    priority_rank=99,
                    sequence=self._next_sequence(),
                    payload={},
                    owner_id="",
                    request_id="shutdown",
                    events=asyncio.Queue(),
                    result=asyncio.get_running_loop().create_future(),
                    queued_at=time.monotonic(),
                )
            )
        if self._workers:
            await asyncio.gather(*self._workers, return_exceptions=True)

    def health(self) -> dict[str, Any]:
        binary_ready = self.settings.runtime_bin.is_file()
        language_model_ready = bool(
            os.environ.get("BRAIN_MODEL_PROVIDER", "").strip()
            and os.environ.get("BRAIN_MODEL_ID", "").strip()
        )
        return {
            "status": "ready" if binary_ready and language_model_ready else "degraded",
            "runtime_binary_configured": binary_ready,
            "language_backend_configured": language_model_ready,
            "loran_model_status": "weights_not_present",
            "active_requests": self._active,
            "queued_requests": self._queue.qsize(),
            "accepted_requests": self._accepted,
            "completed_requests": self._completed,
            "failed_requests": self._failed,
            "worker_count": self.settings.worker_count,
            "queue_capacity": self.settings.queue_capacity,
            "queue_wait_timeout_seconds": self.settings.queue_wait_timeout_seconds,
        }

    def submit(
        self,
        *,
        payload: dict[str, Any],
        owner_id: str,
        priority: str,
    ) -> QueuedRequest:
        if priority not in _PRIORITIES:
            raise ValueError("priority must be high, normal, or low")
        if not _ID_PATTERN.fullmatch(owner_id):
            raise ValueError("user must contain 1 to 128 letters, digits, or . _ : -")
        if not self.settings.runtime_bin.is_file():
            raise RuntimeUnavailable("Brain runtime binary is not installed")
        if not (
            os.environ.get("BRAIN_MODEL_PROVIDER", "").strip()
            and os.environ.get("BRAIN_MODEL_ID", "").strip()
        ):
            raise RuntimeUnavailable("No language model backend is configured for the current Brain runtime")
        loop = asyncio.get_running_loop()
        request_id = "chatcmpl-" + uuid.uuid4().hex
        job = QueuedRequest(
            priority_rank=_PRIORITIES[priority],
            sequence=self._next_sequence(),
            payload=payload,
            owner_id=owner_id,
            request_id=request_id,
            events=asyncio.Queue(),
            result=loop.create_future(),
            queued_at=time.monotonic(),
        )
        try:
            self._queue.put_nowait(job)
        except asyncio.QueueFull as exc:
            raise QueueFull("Brain request queue is full") from exc
        self._accepted += 1
        return job

    async def _worker(self, worker_index: int) -> None:
        while True:
            job = await self._queue.get()
            if job.request_id == "shutdown":
                self._queue.task_done()
                return
            self._active += 1
            try:
                if time.monotonic() - job.queued_at > self.settings.queue_wait_timeout_seconds:
                    raise RuntimeUnavailable("Request exceeded the maximum queue wait")
                result = await asyncio.wait_for(
                    self._execute(job), timeout=self.settings.request_timeout_seconds
                )
                self._completed += 1
                if not job.result.done():
                    job.result.set_result(result)
            except asyncio.CancelledError:
                if not job.result.done():
                    job.result.set_exception(RuntimeUnavailable("Brain worker stopped"))
                raise
            except Exception as exc:
                self._failed += 1
                logger.warning("Brain request failed request_id=%s worker=%s error=%s", job.request_id, worker_index, type(exc).__name__)
                if not job.result.done():
                    job.result.set_exception(exc)
            finally:
                self._active -= 1
                await job.events.put(_END)
                self._queue.task_done()

    async def _execute(self, job: QueuedRequest) -> dict[str, Any]:
        payload = job.payload
        session_id = "api-" + uuid.uuid4().hex
        task_id = "task-" + job.request_id.removeprefix("chatcmpl-")
        effort_level = payload.get("effort_level", "medium")
        if effort_level not in _EFFORT_LEVELS:
            raise ValueError("effort_level must be low, medium, high, extra, or max")
        user_text, instructions = _messages_to_runtime_input(payload["messages"])
        runtime_input = {
            "type": "user_message",
            "text": user_text,
            "task_id": task_id,
            "effort_level": effort_level,
            "platform_context": {
                "platform_id": "web",
                "version": os.environ.get("BRAIN_PLATFORM_CONTEXT_VERSION", "1"),
                "instructions": instructions,
                "skills": [],
            },
        }
        commands = [runtime_input, {"type": "end_session"}]
        stdin_bytes = "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in commands).encode()
        child_env = os.environ.copy()
        child_env["BRAIN_ENVIRONMENT"] = self.settings.environment_id
        child = await asyncio.create_subprocess_exec(
            str(self.settings.runtime_bin),
            "session",
            self.settings.environment_id,
            job.owner_id,
            session_id,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=child_env,
        )
        assert child.stdin is not None and child.stdout is not None and child.stderr is not None
        child.stdin.write(stdin_bytes)
        await child.stdin.drain()
        child.stdin.close()

        stderr_task = asyncio.create_task(child.stderr.read())
        assistant_text = ""
        usage = Usage()
        final_state = "running"
        try:
            async for raw_line in child.stdout:
                if len(raw_line) > 64 * 1024:
                    raise RuntimeUnavailable("Brain runtime emitted an oversized event")
                try:
                    event = json.loads(raw_line)
                except (json.JSONDecodeError, UnicodeDecodeError):
                    raise RuntimeUnavailable("Brain runtime emitted malformed NDJSON") from None
                if not isinstance(event, dict):
                    continue
                event_type = event.get("type")
                if event_type == "assistant_message":
                    assistant_text = event.get("text", "")
                elif event_type == "progress" and event.get("phase") == "model_response":
                    usage.add(event)
                elif event_type == "turn_completed":
                    final_state = "completed"
                elif event_type == "turn_failed":
                    final_state = "failed"
                    raise RuntimeUnavailable("Brain runtime could not complete the request")
                await job.events.put(event)
            return_code = await child.wait()
            stderr = await stderr_task
        except BaseException:
            if child.returncode is None:
                child.kill()
                await child.wait()
            await asyncio.gather(stderr_task, return_exceptions=True)
            raise

        if return_code != 0:
            raise RuntimeUnavailable(
                "Brain runtime exited before completing the request"
            )
        if final_state != "completed" or not assistant_text:
            raise RuntimeUnavailable("Brain runtime returned no completed assistant message")
        return {
            "id": job.request_id,
            "model": payload["model"],
            "content": assistant_text,
            "usage": usage.as_response(),
            "usage_status": "provider_reported" if usage.complete else "unavailable_or_partial",
        }

    def _next_sequence(self) -> int:
        self._sequence += 1
        return self._sequence


class Usage:
    def __init__(self) -> None:
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.seen_model_stages = 0
        self.missing_model_stages = 0

    @property
    def complete(self) -> bool:
        return self.seen_model_stages > 0 and self.missing_model_stages == 0

    def add(self, event: dict[str, Any]) -> None:
        if event.get("state") != "completed":
            return
        self.seen_model_stages += 1
        prompt = event.get("prompt_tokens")
        completion = event.get("completion_tokens")
        if type(prompt) is not int or type(completion) is not int:
            self.missing_model_stages += 1
            return
        self.prompt_tokens += prompt
        self.completion_tokens += completion

    def as_response(self) -> dict[str, int] | None:
        if not self.complete:
            return None
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.prompt_tokens + self.completion_tokens,
        }


def _messages_to_runtime_input(messages: list[dict[str, str]]) -> tuple[str, str]:
    system_parts: list[str] = []
    conversation: list[str] = []
    total_chars = 0
    for message in messages:
        role, content = message["role"], message["content"]
        total_chars += len(content)
        if role in {"system", "developer"}:
            system_parts.append(content)
        else:
            conversation.append(f"{role}:\n{content}")
    if total_chars > 18_000:
        raise ValueError("messages exceed the Brain runtime 20,000-character session limit")
    if not any(message["role"] == "user" for message in messages):
        raise ValueError("messages must include at least one user message")
    return "\n\n".join(conversation), "\n\n".join(system_parts)


class QueueFull(RuntimeError):
    pass


class RuntimeUnavailable(RuntimeError):
    pass
