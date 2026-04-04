from __future__ import annotations

import json
import logging
import select
import subprocess
import uuid
from abc import ABC, abstractmethod
from typing import Any
from typing import Generator

logger = logging.getLogger(__name__)

class Backend(ABC):
    name: str

    def __init__(self, timeout: int = 120):
        self.timeout = timeout

    @abstractmethod
    def complete(
        self, messages: list[dict], model: str, **kwargs
    ) -> tuple[str | None, dict, list[dict[str, Any]] | None]:
        """Run a completion and return (response_text, usage_dict, tool_calls)."""

    @abstractmethod
    def stream(
        self, messages: list[dict], model: str, **kwargs
    ) -> Generator[dict[str, Any], None, None]:
        """Yield stream events (text/tool deltas)."""

    @abstractmethod
    def available_models(self) -> list[str]:
        """Return list of model IDs this backend supports."""


class ClaudeBackend(Backend):
    """Claude backend using stream-json protocol for native tool execution and streaming."""

    name = "claude"
    MODELS = [
        "claude-opus-4-6",
        "claude-opus-4-5",
        "claude-sonnet-4-6",
        "claude-haiku-4-5-20251001",
        "opus",
        "sonnet",
        "haiku",
    ]

    def _build_cmd(self, model: str) -> list[str]:
        return [
            "claude", "-p",
            "--input-format", "stream-json",
            "--output-format", "stream-json",
            "--verbose",
            "--include-partial-messages",
            "--model", model,
        ]

    @staticmethod
    def _build_input_message(messages: list[dict]) -> str | list[dict[str, Any]]:
        """Convert OpenAI messages to stream-json input content.

        Returns a plain string for text-only, or a list of Anthropic content
        blocks when images are present.
        """
        system_parts: list[str] = []
        text_parts: list[str] = []
        images: list[dict[str, Any]] = []

        for msg in messages:
            role = msg.get("role", "")
            content = msg.get("content")

            if role == "system":
                if isinstance(content, str) and content:
                    system_parts.append(content)
                continue

            if role == "user":
                if isinstance(content, str):
                    text_parts.append(content)
                elif isinstance(content, list):
                    for part in content:
                        if not isinstance(part, dict):
                            continue
                        if part.get("type") == "text":
                            text_parts.append(part.get("text", ""))
                        elif part.get("type") == "image_url":
                            url_obj = part.get("image_url", {})
                            url = url_obj.get("url", "") if isinstance(url_obj, dict) else str(url_obj)
                            if url.startswith("data:"):
                                # data:image/png;base64,AAAA... → Anthropic base64 block
                                header, _, b64data = url.partition(",")
                                media_type = header.split(";")[0].split(":")[1] if ":" in header else "image/png"
                                images.append({
                                    "type": "image",
                                    "source": {
                                        "type": "base64",
                                        "media_type": media_type,
                                        "data": b64data,
                                    },
                                })
                            elif url:
                                images.append({
                                    "type": "image",
                                    "source": {"type": "url", "url": url},
                                })
                continue

            if role == "assistant":
                if isinstance(content, str) and content:
                    text_parts.append(f"Assistant: {content}")
                tool_calls = msg.get("tool_calls")
                if isinstance(tool_calls, list):
                    for tc in tool_calls:
                        fn = tc.get("function", {})
                        text_parts.append(
                            f"Assistant called {fn.get('name', '')}: {fn.get('arguments', '')}"
                        )
                continue

            if role == "tool":
                tool_id = msg.get("tool_call_id", "")
                text_parts.append(f"Tool result [{tool_id}]: {content if isinstance(content, str) else ''}")

        prompt = "\n\n".join(text_parts)
        if system_parts:
            prompt = "\n\n".join(system_parts) + "\n\n" + prompt

        if not images:
            return prompt

        # Build Anthropic content array with text + images
        content_blocks: list[dict[str, Any]] = []
        if prompt:
            content_blocks.append({"type": "text", "text": prompt})
        content_blocks.extend(images)
        return content_blocks

    def _run_stream_json(
        self, messages: list[dict], model: str
    ) -> Generator[dict[str, Any], None, None]:
        """Spawn a claude process, send message, yield NDJSON events until result."""
        content = self._build_input_message(messages)
        input_msg = json.dumps({
            "type": "user",
            "message": {"role": "user", "content": content},
        })

        cmd = self._build_cmd(model)
        logger.info("stream-json: %s", " ".join(cmd[:6]) + " ...")

        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

        try:
            if proc.stdin is None or proc.stdout is None:
                raise RuntimeError("Process stdin/stdout not available")

            proc.stdin.write(input_msg.encode() + b"\n")
            proc.stdin.close()

            while True:
                ready, _, _ = select.select([proc.stdout], [], [], self.timeout)
                if not ready:
                    logger.error("stream-json: readline timeout (%ds) for %s", self.timeout, model)
                    proc.kill()
                    raise RuntimeError(f"Claude process timed out after {self.timeout}s")
                raw = proc.stdout.readline()
                if not raw:
                    break
                line = raw.decode().strip()
                if not line:
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue

                # Skip init/rate_limit events
                etype = event.get("type")
                if etype in ("system", "rate_limit_event"):
                    if etype == "system":
                        logger.info("stream-json: %s ready, tools=%d", model, len(event.get("tools", [])))
                    continue

                yield event

                if etype == "result":
                    return

        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait()

    def stream(
        self, messages: list[dict], model: str, **kwargs
    ) -> Generator[dict[str, Any], None, None]:
        """Stream events from claude CLI, translating stream_event deltas to our format."""
        tool_call_count = 0  # OpenAI tool_calls index (only increments for tool_use blocks)
        in_tool_use = False  # track if current content block is tool_use

        for event in self._run_stream_json(messages, model):
            etype = event.get("type")

            if etype == "stream_event":
                inner = event.get("event", {})
                inner_type = inner.get("type")

                if inner_type == "content_block_delta":
                    delta = inner.get("delta", {})
                    delta_type = delta.get("type")

                    if delta_type == "text_delta":
                        text = delta.get("text", "")
                        if text:
                            yield {"type": "text_delta", "text": text}

                    elif delta_type == "input_json_delta" and in_tool_use:
                        partial = delta.get("partial_json", "")
                        if partial:
                            yield {
                                "type": "tool_call_delta",
                                "tool_call": {
                                    "index": tool_call_count,
                                    "function": {"arguments": partial},
                                },
                            }

                elif inner_type == "content_block_start":
                    block = inner.get("content_block", {})
                    if block.get("type") == "tool_use":
                        in_tool_use = True
                        name = block.get("name", "")
                        tool_id = block.get("id", f"call_{uuid.uuid4().hex[:12]}")
                        logger.debug("stream-json tool_use start: %s id=%s", name, tool_id)
                        yield {
                            "type": "tool_call_delta",
                            "tool_call": {
                                "index": tool_call_count,
                                "id": tool_id,
                                "type": "function",
                                "function": {"name": name, "arguments": ""},
                            },
                        }
                    else:
                        in_tool_use = False

                elif inner_type == "content_block_stop":
                    if in_tool_use:
                        tool_call_count += 1
                        in_tool_use = False

            elif etype == "result":
                # Extract usage from final result
                usage_raw = event.get("usage", {})
                yield {
                    "type": "result",
                    "usage": {
                        "prompt_tokens": usage_raw.get("input_tokens", 0)
                        + usage_raw.get("cache_read_input_tokens", 0),
                        "completion_tokens": usage_raw.get("output_tokens", 0),
                        "total_tokens": (
                            usage_raw.get("input_tokens", 0)
                            + usage_raw.get("cache_read_input_tokens", 0)
                            + usage_raw.get("output_tokens", 0)
                        ),
                    },
                }

    def complete(
        self, messages: list[dict], model: str, **kwargs
    ) -> tuple[str | None, dict, list[dict[str, Any]] | None]:
        """Collect stream into a complete response."""
        text_parts: list[str] = []
        usage: dict = {}
        tool_calls: list[dict[str, Any]] = []
        current_tool: dict[str, Any] | None = None

        for event in self.stream(messages, model, **kwargs):
            etype = event.get("type")

            if etype == "text_delta":
                text_parts.append(event.get("text", ""))

            elif etype == "tool_call_delta":
                tc = event.get("tool_call", {})
                if "id" in tc:
                    # New tool call start
                    if current_tool is not None:
                        tool_calls.append(current_tool)
                    current_tool = {
                        "id": tc["id"],
                        "type": "function",
                        "function": {
                            "name": tc.get("function", {}).get("name", ""),
                            "arguments": "",
                        },
                    }
                elif current_tool is not None:
                    current_tool["function"]["arguments"] += tc.get("function", {}).get("arguments", "")

            elif etype == "result":
                usage = event.get("usage", {})

        if current_tool is not None:
            tool_calls.append(current_tool)

        text = "".join(text_parts) or None
        return text, usage, tool_calls if tool_calls else None

    def available_models(self) -> list[str]:
        return list(self.MODELS)


BACKENDS: dict[str, type[Backend]] = {
    "claude": ClaudeBackend,
}
