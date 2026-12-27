from __future__ import annotations

import asyncio
import hmac
import json
import logging
import time
from contextlib import asynccontextmanager
from typing import Any, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .config import Settings
from .service import QueueFull, RuntimeService, RuntimeUnavailable


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("brain.services.api")


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ChatMessage(StrictModel):
    role: Literal["system", "developer", "user", "assistant"]
    content: str = Field(min_length=1, max_length=18_000)


class StreamOptions(StrictModel):
    include_usage: bool = False


class ChatRequest(StrictModel):
    model: Literal["brain-runtime"]
    messages: list[ChatMessage] = Field(min_length=1, max_length=64)
    user: str = Field(min_length=1, max_length=128)
    effort_level: Literal["low", "medium", "high", "extra", "max"] = "medium"
    priority: Literal["high", "normal", "low"] = "normal"
    stream: bool = False
    stream_options: StreamOptions | None = None

    @field_validator("user")
    @classmethod
    def validate_user_id(cls, value: str) -> str:
        if not value.isascii() or not all(char.isalnum() or char in "._:-" for char in value):
            raise ValueError("user must contain only letters, digits, or . _ : -")
        return value

    @model_validator(mode="after")
    def validate_message_budget(self) -> "ChatRequest":
        if not any(message.role == "user" for message in self.messages):
            raise ValueError("messages must include at least one user message")
        if sum(len(message.content) for message in self.messages) > 18_000:
            raise ValueError("messages exceed the Brain runtime 20,000-character session limit")
        if sum(
            len(message.content)
            for message in self.messages
            if message.role in {"system", "developer"}
        ) > 8_000:
            raise ValueError("system and developer instructions exceed the Brain runtime 8,000-character limit")
        return self


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = Settings.from_env()
    service = RuntimeService(settings)
    await service.start()
    app.state.settings = settings
    app.state.service = service
    yield
    await service.stop()


app = FastAPI(title="Brain API", version="0.1.0", docs_url=None, redoc_url=None, lifespan=lifespan)


@app.exception_handler(HTTPException)
async def provider_error_response(request: Request, exc: HTTPException) -> JSONResponse:
    error_type = "authentication_error" if exc.status_code == 401 else (
        "invalid_request_error" if exc.status_code in {400, 422} else "server_error"
    )
    detail = exc.detail if isinstance(exc.detail, str) else "Request validation failed"
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": {"message": detail, "type": error_type}},
        headers=exc.headers,
    )


@app.exception_handler(RequestValidationError)
async def validation_error_response(request: Request, exc: RequestValidationError) -> JSONResponse:
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={
            "error": {
                "message": "Request validation failed",
                "type": "invalid_request_error",
                "details": [
                    {"loc": item.get("loc", []), "msg": item.get("msg", "Invalid value"), "type": item.get("type", "value_error")}
                    for item in exc.errors()
                ],
            }
        },
    )


async def authenticate(
    request: Request,
    authorization: str | None = Header(default=None),
) -> None:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid API key")
    candidate = authorization[7:].strip()
    expected = request.app.state.settings.api_key
    if not hmac.compare_digest(candidate, expected):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid API key")


@app.get("/healthz")
async def health(request: Request) -> dict[str, Any]:
    return request.app.state.service.health()


@app.get("/v1/models", dependencies=[Depends(authenticate)])
async def list_models() -> dict[str, Any]:
    return {
        "object": "list",
        "data": [
            {
                "id": "brain-runtime",
                "object": "model",
                "owned_by": "brain",
                "status": "runtime_adapter",
                "loran_model_status": "weights_not_present",
            }
        ],
    }


@app.post("/v1/chat/completions", dependencies=[Depends(authenticate)])
async def create_chat_completion(body: ChatRequest, request: Request):
    service: RuntimeService = request.app.state.service
    try:
        job = service.submit(
            payload=body.model_dump(),
            owner_id=body.user,
            priority=body.priority,
        )
    except QueueFull as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Brain request queue is full; retry after capacity is available",
            headers={"Retry-After": "1"},
        ) from exc
    except RuntimeUnavailable as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc

    if body.stream:
        return StreamingResponse(
            _stream_completion(
                job,
                include_usage=bool(body.stream_options and body.stream_options.include_usage),
            ),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    try:
        result = await job.result
    except (RuntimeUnavailable, asyncio.TimeoutError) as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
    return {
        "id": result["id"],
        "object": "chat.completion",
        "created": int(time.time()),
        "model": result["model"],
        "choices": [{"index": 0, "message": {"role": "assistant", "content": result["content"]}, "finish_reason": "stop"}],
        "usage": result["usage"],
        "brain_usage_status": result["usage_status"],
    }


async def _stream_completion(job, *, include_usage: bool):
    created = int(time.time())
    content_sent = False
    try:
        while True:
            try:
                item = await asyncio.wait_for(job.events.get(), timeout=15.0)
            except asyncio.TimeoutError:
                yield ": keep-alive\n\n"
                continue
            if not isinstance(item, dict):
                break
            event_type = item.get("type")
            if event_type == "assistant_message" and not content_sent:
                content_sent = True
                yield _sse({
                    "id": job.request_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": job.payload["model"],
                    "choices": [{"index": 0, "delta": {"role": "assistant", "content": item.get("text", "")}, "finish_reason": None}],
                })
            elif event_type == "progress":
                yield "event: brain.progress\ndata: " + json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n\n"
            elif event_type in {"clarification_requested", "plan_proposed", "turn_failed"}:
                yield "event: brain." + event_type + "\ndata: " + json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n\n"
        result = await job.result
        if not content_sent:
            yield "event: brain.error\ndata: " + json.dumps({"message": "Brain runtime returned no assistant message"}) + "\n\n"
            return
        yield _sse({
            "id": result["id"],
            "object": "chat.completion.chunk",
            "created": created,
            "model": result["model"],
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        })
        if include_usage:
            yield _sse({
                "id": result["id"],
                "object": "chat.completion.chunk",
                "created": created,
                "model": result["model"],
                "choices": [],
                "usage": result["usage"],
                "brain_usage_status": result["usage_status"],
            })
        yield "data: [DONE]\n\n"
    except Exception as exc:
        logger.warning("stream failed request_id=%s error=%s", job.request_id, type(exc).__name__)
        yield "event: brain.error\ndata: " + json.dumps({"message": "Brain request failed"}) + "\n\n"


def _sse(data: dict[str, Any]) -> str:
    return "data: " + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n\n"
