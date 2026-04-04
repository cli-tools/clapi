from __future__ import annotations

import argparse
import logging
import subprocess
import time
import uuid

import uvicorn
from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from .backends import ClaudeBackend, Backend
from .models import (
    ChatCompletionChunk,
    ChatCompletionResponse,
    ChatCompletionRequest,
    Choice,
    ChoiceMessage,
    ChunkChoice,
    DeltaMessage,
    ModelInfo,
    ModelList,
    Usage,
)

logger = logging.getLogger("clapi")

app = FastAPI(title="clapi", description="OpenAI-compatible API backed by local CLI tools")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Populated at startup
_backend: Backend | None = None
_api_key: str | None = None


def _check_auth(authorization: str | None):
    if _api_key is None:
        return
    if not authorization:
        raise HTTPException(status_code=401, detail="Missing Authorization header")
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "bearer" or token != _api_key:
        raise HTTPException(status_code=401, detail="Invalid API key")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/v1/models")
def list_models(authorization: str | None = Header(None)):
    _check_auth(authorization)
    models = _backend.available_models() if _backend else []
    return ModelList(data=[ModelInfo(id=m) for m in models])


@app.post("/v1/chat/completions")
def chat_completions(
    request: ChatCompletionRequest,
    authorization: str | None = Header(None),
):
    _check_auth(authorization)

    if _backend is None:
        raise HTTPException(status_code=503, detail="No backend configured")

    backend = _backend
    model = request.model
    logger.info("chat request: model=%s stream=%s", model, request.stream)
    logger.debug("chat request payload: %s", request.model_dump_json(exclude_none=True))
    messages = [m.model_dump() for m in request.messages]
    tools = [t.model_dump() for t in (request.tools or [])]
    raw_tool_choice = request.tool_choice
    tool_choice: str | dict | None
    if raw_tool_choice is None or isinstance(raw_tool_choice, str):
        tool_choice = raw_tool_choice
    else:
        tool_choice = raw_tool_choice.model_dump()

    if request.stream:
        return _stream_response(backend, messages, model, tools=tools, tool_choice=tool_choice)
    else:
        return _complete_response(backend, messages, model, tools=tools, tool_choice=tool_choice)


def _complete_response(
    backend: Backend,
    messages: list[dict],
    model: str,
    tools: list[dict] | None = None,
    tool_choice: str | dict | None = None,
):
    try:
        text, usage_info, tool_calls = backend.complete(
            messages,
            model,
            tools=tools,
            tool_choice=tool_choice,
        )
    except subprocess.TimeoutExpired:
        raise HTTPException(status_code=504, detail="CLI subprocess timed out")
    except RuntimeError as e:
        raise HTTPException(status_code=502, detail=str(e))

    return ChatCompletionResponse(
        model=model,
        choices=[
            Choice(
                message=ChoiceMessage(content=text, tool_calls=tool_calls),
                finish_reason="stop",
            )
        ],
        usage=Usage(**usage_info) if usage_info else Usage(),
    )


def _stream_response(
    backend: Backend,
    messages: list[dict],
    model: str,
    tools: list[dict] | None = None,
    tool_choice: str | dict | None = None,
):
    chunk_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    created = int(time.time())

    def generate():
        # Initial chunk with role only (no content field — matches OpenAI format)
        first_chunk = ChatCompletionChunk(
            id=chunk_id,
            created=created,
            model=model,
            choices=[ChunkChoice(delta=DeltaMessage(role="assistant"))],
        )
        yield f"data: {first_chunk.model_dump_json(exclude_none=True)}\n\n"

        finish_reason = "stop"
        try:
            for event in backend.stream(
                messages,
                model,
                tools=tools,
                tool_choice=tool_choice,
            ):
                if event.get("type") == "text_delta":
                    text = event.get("text", "")
                    if not text:
                        continue
                    chunk = ChatCompletionChunk(
                        id=chunk_id,
                        created=created,
                        model=model,
                        choices=[ChunkChoice(delta=DeltaMessage(content=text))],
                    )
                    yield f"data: {chunk.model_dump_json(exclude_none=True)}\n\n"
                    continue

                if event.get("type") == "tool_call_delta":
                    tool_call = event.get("tool_call")
                    if not tool_call:
                        continue
                    chunk = ChatCompletionChunk(
                        id=chunk_id,
                        created=created,
                        model=model,
                        choices=[ChunkChoice(delta=DeltaMessage(tool_calls=[tool_call]))],
                    )
                    yield f"data: {chunk.model_dump_json(exclude_none=True)}\n\n"
        except Exception as e:
            logger.error("Stream error: %s", e)

        # Final chunk with finish_reason
        final_chunk = ChatCompletionChunk(
            id=chunk_id,
            created=created,
            model=model,
            choices=[ChunkChoice(delta=DeltaMessage(), finish_reason=finish_reason)],
        )
        yield f"data: {final_chunk.model_dump_json(exclude_none=True)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")


def main():
    parser = argparse.ArgumentParser(
        description="OpenAI-compatible API server backed by local CLI tools"
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host to bind to (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8080,
        help="Port to listen on (default: 8080)",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="Require this API key from clients (optional)",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=120,
        help="CLI subprocess timeout in seconds (default: 120)",
    )
    parser.add_argument(
        "--log-level",
        default="info",
        choices=["debug", "info", "warning", "error"],
        help="Log level (default: info)",
    )

    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper()),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler("/tmp/clapi.log", mode="a", encoding="utf-8"),
        ],
        force=True,
    )

    global _backend, _api_key

    _backend = ClaudeBackend(timeout=args.timeout)
    _api_key = args.api_key

    logger.info(
        "Starting clapi server: models=%s on %s:%d",
        ",".join(_backend.available_models()),
        args.host,
        args.port,
    )

    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)


if __name__ == "__main__":
    main()
