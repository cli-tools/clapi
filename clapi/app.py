from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
import time
import uuid

import uvicorn
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from .backends import BACKENDS, Backend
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
    return {"status": "ok", "backend": _backend.name if _backend else "none"}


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

    # Resolve backend: check for "backend:model" prefix syntax
    backend = _backend
    model = request.model

    if ":" in model:
        prefix, _, model_name = model.partition(":")
        if prefix in BACKENDS:
            backend = BACKENDS[prefix](
                default_model=_backend.default_model,
                timeout=_backend.timeout,
            )
            model = model_name

    messages = [m.model_dump() for m in request.messages]

    if request.stream:
        return _stream_response(backend, messages, model)
    else:
        return _complete_response(backend, messages, model)


def _complete_response(backend: Backend, messages: list[dict], model: str):
    try:
        text, usage_info = backend.complete(messages, model)
    except subprocess.TimeoutExpired:
        raise HTTPException(status_code=504, detail="CLI subprocess timed out")
    except RuntimeError as e:
        raise HTTPException(status_code=502, detail=str(e))

    return ChatCompletionResponse(
        model=model,
        choices=[Choice(message=ChoiceMessage(content=text))],
        usage=Usage(**usage_info) if usage_info else Usage(),
    )


def _stream_response(backend: Backend, messages: list[dict], model: str):
    chunk_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    created = int(time.time())

    def generate():
        # Initial chunk with role
        first_chunk = ChatCompletionChunk(
            id=chunk_id,
            created=created,
            model=model,
            choices=[ChunkChoice(delta=DeltaMessage(role="assistant", content=""))],
        )
        yield f"data: {first_chunk.model_dump_json(exclude_none=True)}\n\n"

        try:
            for text in backend.stream(messages, model):
                chunk = ChatCompletionChunk(
                    id=chunk_id,
                    created=created,
                    model=model,
                    choices=[ChunkChoice(delta=DeltaMessage(content=text))],
                )
                yield f"data: {chunk.model_dump_json(exclude_none=True)}\n\n"
        except Exception as e:
            logger.error("Stream error: %s", e)

        # Final chunk with finish_reason
        final_chunk = ChatCompletionChunk(
            id=chunk_id,
            created=created,
            model=model,
            choices=[ChunkChoice(delta=DeltaMessage(), finish_reason="stop")],
        )
        yield f"data: {final_chunk.model_dump_json(exclude_none=True)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")


def main():
    parser = argparse.ArgumentParser(
        description="OpenAI-compatible API server backed by local CLI tools"
    )
    parser.add_argument(
        "--backend",
        choices=list(BACKENDS.keys()),
        default="claude",
        help="CLI backend to use (default: claude)",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Default model to pass to the CLI backend",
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
    )

    global _backend, _api_key

    backend_cls = BACKENDS[args.backend]
    _backend = backend_cls(default_model=args.model, timeout=args.timeout)
    _api_key = args.api_key

    logger.info(
        "Starting clapi server: backend=%s model=%s on %s:%d",
        args.backend,
        args.model or "(default)",
        args.host,
        args.port,
    )

    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)


if __name__ == "__main__":
    main()
