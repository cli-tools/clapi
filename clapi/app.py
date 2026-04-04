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

from .backends import ClaudeBackend, CLITimeoutError, Backend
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


def _extract_system_prompt(messages: list[dict]) -> tuple[str | None, list[dict]]:
    """Separate system messages from the conversation.

    Returns (system_prompt, remaining_messages).  Multiple system messages
    are concatenated with blank lines.
    """
    system_parts: list[str] = []
    remaining: list[dict] = []
    for msg in messages:
        if msg.get("role") == "system":
            content = msg.get("content")
            if isinstance(content, str) and content:
                system_parts.append(content)
            elif isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "text":
                        text = part.get("text", "")
                        if text:
                            system_parts.append(text)
        else:
            remaining.append(msg)
    system_prompt = "\n\n".join(system_parts) if system_parts else None
    return system_prompt, remaining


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

    model = request.model
    messages = [m.model_dump() for m in request.messages]
    system_prompt, messages = _extract_system_prompt(messages)

    if request.tools:
        logger.warning(
            "Request includes %d tool definition(s) — tools are not supported "
            "by the CLI backend and will be ignored",
            len(request.tools),
        )
    if request.tool_choice:
        logger.warning("tool_choice is not supported and will be ignored")

    logger.info(
        "chat request: model=%s stream=%s system=%s",
        model,
        request.stream,
        bool(system_prompt),
    )
    logger.debug(
        "chat request payload: %s",
        request.model_dump_json(exclude_none=True),
    )

    if request.stream:
        return _stream_response(_backend, messages, model, system_prompt=system_prompt)
    else:
        return _complete_response(
            _backend, messages, model, system_prompt=system_prompt
        )


def _complete_response(
    backend: Backend,
    messages: list[dict],
    model: str,
    *,
    system_prompt: str | None = None,
):
    try:
        text, usage_info = backend.complete(
            messages, model, system_prompt=system_prompt
        )
    except CLITimeoutError as e:
        raise HTTPException(status_code=504, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=502, detail=str(e))

    return ChatCompletionResponse(
        model=model,
        choices=[
            Choice(
                message=ChoiceMessage(content=text),
                finish_reason="stop",
            )
        ],
        usage=Usage(**usage_info) if usage_info else Usage(),
    )


def _stream_response(
    backend: Backend,
    messages: list[dict],
    model: str,
    *,
    system_prompt: str | None = None,
):
    chunk_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    created = int(time.time())

    def generate():
        # Initial chunk with role only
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
                messages, model, system_prompt=system_prompt
            ):
                etype = event.get("type")

                if etype == "error":
                    finish_reason = "error"
                    logger.error("Stream error from backend: %s", event.get("error"))
                    break

                if etype == "thinking_delta":
                    text = event.get("text", "")
                    if not text:
                        continue
                    chunk = ChatCompletionChunk(
                        id=chunk_id,
                        created=created,
                        model=model,
                        choices=[
                            ChunkChoice(
                                delta=DeltaMessage(reasoning_content=text)
                            )
                        ],
                    )
                    yield f"data: {chunk.model_dump_json(exclude_none=True)}\n\n"

                elif etype == "text_delta":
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

        except Exception as e:
            logger.error("Stream error: %s", e)
            finish_reason = "error"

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
