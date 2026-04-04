from __future__ import annotations

import json
import logging
import os
import select
import subprocess
import tempfile
import threading
from abc import ABC, abstractmethod
from html import escape as html_escape
from typing import Any, Generator

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT_FILE_THRESHOLD = 100_000  # bytes


class CLITimeoutError(RuntimeError):
    """Raised when the Claude CLI process exceeds the configured timeout."""


class Backend(ABC):
    name: str

    def __init__(self, timeout: int = 120):
        self.timeout = timeout

    @abstractmethod
    def complete(
        self,
        messages: list[dict],
        model: str,
        *,
        system_prompt: str | None = None,
    ) -> tuple[str | None, dict]:
        """Run a completion and return (response_text, usage_dict)."""

    @abstractmethod
    def stream(
        self,
        messages: list[dict],
        model: str,
        *,
        system_prompt: str | None = None,
    ) -> Generator[dict[str, Any], None, None]:
        """Yield stream events (text/thinking deltas, result, error)."""

    @abstractmethod
    def available_models(self) -> list[str]:
        """Return list of model IDs this backend supports."""


class ClaudeBackend(Backend):
    """Claude backend using stream-json protocol for pure inference (no tools)."""

    name = "claude"
    MODELS = ["opus", "sonnet", "haiku"]

    def _build_cmd(
        self,
        model: str,
        *,
        system_prompt: str | None = None,
    ) -> tuple[list[str], str | None]:
        """Build the CLI command. Returns (cmd, tempfile_path_or_None)."""
        cmd = [
            "claude",
            "-p",
            "--no-session-persistence",
            "--tools",
            "",
            "--input-format",
            "stream-json",
            "--output-format",
            "stream-json",
            "--verbose",
            "--include-partial-messages",
            "--model",
            model,
        ]

        tmp_path = None
        if system_prompt:
            if len(system_prompt.encode()) > _SYSTEM_PROMPT_FILE_THRESHOLD:
                # Large system prompt: write to tempfile, use --system-prompt-file
                fd, tmp_path = tempfile.mkstemp(suffix=".txt", prefix="clapi-sys-")
                os.write(fd, system_prompt.encode())
                os.close(fd)
                cmd.extend(["--system-prompt-file", tmp_path])
            else:
                cmd.extend(["--system-prompt", system_prompt])

        return cmd, tmp_path

    @staticmethod
    def _build_input_content(messages: list[dict]) -> str | list[dict[str, Any]]:
        """Convert OpenAI messages (system already extracted) to stream-json input.

        Since the CLI only accepts a single user message, multi-turn history is
        formatted as a structured transcript inside <conversation_history> tags.
        The final user message is placed after the history block as the direct
        instruction.  Images from the final user turn are passed as Anthropic
        content blocks.
        """
        # Find the last user message index
        last_user_idx = -1
        for i in range(len(messages) - 1, -1, -1):
            if messages[i].get("role") == "user":
                last_user_idx = i
                break

        history_parts: list[str] = []
        final_user_parts: list[str] = []
        images: list[dict[str, Any]] = []

        for i, msg in enumerate(messages):
            role = msg.get("role", "")
            content = msg.get("content")
            is_final_user = i == last_user_idx

            # Guard: system messages should already be extracted, but handle gracefully
            if role == "system":
                if isinstance(content, str) and content:
                    history_parts.append(f"[System]: {html_escape(content)}")
                continue

            if role == "user":
                text_pieces: list[str] = []
                if isinstance(content, str):
                    text_pieces.append(content)
                elif isinstance(content, list):
                    for part in content:
                        if not isinstance(part, dict):
                            continue
                        if part.get("type") == "text":
                            text_pieces.append(part.get("text", ""))
                        elif part.get("type") == "image_url":
                            url_obj = part.get("image_url", {})
                            url = (
                                url_obj.get("url", "")
                                if isinstance(url_obj, dict)
                                else str(url_obj)
                            )
                            if url.startswith("data:"):
                                header, _, b64data = url.partition(",")
                                media_type = (
                                    header.split(";")[0].split(":")[1]
                                    if ":" in header
                                    else "image/png"
                                )
                                images.append(
                                    {
                                        "type": "image",
                                        "source": {
                                            "type": "base64",
                                            "media_type": media_type,
                                            "data": b64data,
                                        },
                                    }
                                )
                            elif url:
                                images.append(
                                    {
                                        "type": "image",
                                        "source": {"type": "url", "url": url},
                                    }
                                )

                combined = "\n".join(text_pieces)
                if is_final_user:
                    final_user_parts.append(combined)
                else:
                    history_parts.append(f"[User]: {html_escape(combined)}")
                continue

            if role == "assistant":
                parts: list[str] = []
                if isinstance(content, str) and content:
                    parts.append(html_escape(content))
                tool_calls = msg.get("tool_calls")
                if isinstance(tool_calls, list):
                    for tc in tool_calls:
                        fn = tc.get("function", {})
                        name = fn.get("name", "")
                        args = fn.get("arguments", "")
                        parts.append(
                            f'[Called tool "{html_escape(name)}"]: {html_escape(args)}'
                        )
                if parts:
                    history_parts.append(f"[Assistant]: {chr(10).join(parts)}")
                continue

            if role == "tool":
                tool_name = msg.get("name", "")
                tool_id = msg.get("tool_call_id", "")
                label = (
                    f'[Tool result for "{html_escape(tool_name)}"]'
                    if tool_name
                    else f"[Tool result ({html_escape(tool_id)})]"
                )
                result_text = (
                    content
                    if isinstance(content, str)
                    else json.dumps(content)
                    if content
                    else ""
                )
                history_parts.append(f"{label}: {html_escape(result_text)}")

        # Assemble final prompt
        if history_parts and final_user_parts:
            history_block = "\n\n".join(history_parts)
            user_block = "\n".join(final_user_parts)
            prompt = (
                "<conversation_history>\n"
                f"{history_block}\n"
                "</conversation_history>\n\n"
                f"{user_block}"
            )
        elif final_user_parts:
            prompt = "\n".join(final_user_parts)
        elif history_parts:
            prompt = "\n\n".join(history_parts)
        else:
            prompt = ""

        if not images:
            return prompt

        content_blocks: list[dict[str, Any]] = []
        if prompt:
            content_blocks.append({"type": "text", "text": prompt})
        content_blocks.extend(images)
        return content_blocks

    def _run_stream_json(
        self,
        messages: list[dict],
        model: str,
        *,
        system_prompt: str | None = None,
    ) -> Generator[dict[str, Any], None, None]:
        """Spawn a claude process, send message, yield NDJSON events."""
        content = self._build_input_content(messages)
        input_msg = json.dumps(
            {"type": "user", "message": {"role": "user", "content": content}}
        )

        cmd, tmp_path = self._build_cmd(model, system_prompt=system_prompt)
        logger.info("stream-json: %s", " ".join(cmd[:6]) + " ...")

        # Collect stderr in a background thread to prevent deadlock
        stderr_lines: list[str] = []

        def _drain_stderr(pipe):
            try:
                for line in pipe:
                    stderr_lines.append(line.decode(errors="replace").rstrip())
            except Exception:
                pass

        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

        stderr_thread = threading.Thread(
            target=_drain_stderr, args=(proc.stderr,), daemon=True
        )
        stderr_thread.start()

        try:
            if proc.stdin is None or proc.stdout is None:
                raise RuntimeError("Process stdin/stdout not available")

            proc.stdin.write(input_msg.encode() + b"\n")
            proc.stdin.close()

            while True:
                ready, _, _ = select.select([proc.stdout], [], [], self.timeout)
                if not ready:
                    logger.error(
                        "stream-json: readline timeout (%ds) for %s",
                        self.timeout,
                        model,
                    )
                    proc.kill()
                    raise CLITimeoutError(
                        f"Claude process timed out after {self.timeout}s"
                    )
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

                etype = event.get("type")
                if etype in ("system", "rate_limit_event"):
                    if etype == "system":
                        logger.info("stream-json: %s ready", model)
                    continue

                yield event

                if etype == "result":
                    return

        except Exception as exc:
            # Yield an error event so the caller can propagate it
            yield {"type": "error", "error": str(exc)}
            raise

        finally:
            if proc.poll() is None:
                proc.kill()
            rc = proc.wait()
            stderr_thread.join(timeout=2)

            if stderr_lines:
                stderr_text = "\n".join(stderr_lines[:20])
                if rc != 0:
                    logger.error(
                        "claude process failed (rc=%d): %s", rc, stderr_text[:1000]
                    )
                else:
                    logger.debug("claude stderr: %s", stderr_text[:500])

            # Clean up tempfile if we created one
            if tmp_path:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

    def stream(
        self,
        messages: list[dict],
        model: str,
        *,
        system_prompt: str | None = None,
    ) -> Generator[dict[str, Any], None, None]:
        """Stream events from claude CLI, producing incremental text/thinking deltas.

        The CLI sends cumulative assistant message snapshots when
        --include-partial-messages is used.  We diff successive snapshots to
        produce incremental deltas.
        """
        emitted_text_len = 0
        emitted_thinking_len = 0

        for event in self._run_stream_json(
            messages, model, system_prompt=system_prompt
        ):
            etype = event.get("type")

            if etype == "error":
                yield event
                return

            if etype == "assistant":
                message = event.get("message", {})
                content = message.get("content", [])

                full_text = ""
                full_thinking = ""
                for block in content:
                    btype = block.get("type")
                    if btype == "text":
                        full_text += block.get("text", "")
                    elif btype == "thinking":
                        full_thinking += block.get("thinking", "")

                # Yield new thinking delta
                if len(full_thinking) > emitted_thinking_len:
                    new_thinking = full_thinking[emitted_thinking_len:]
                    emitted_thinking_len = len(full_thinking)
                    yield {"type": "thinking_delta", "text": new_thinking}

                # Yield new text delta
                if len(full_text) > emitted_text_len:
                    new_text = full_text[emitted_text_len:]
                    emitted_text_len = len(full_text)
                    yield {"type": "text_delta", "text": new_text}

            elif etype == "result":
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
        self,
        messages: list[dict],
        model: str,
        *,
        system_prompt: str | None = None,
    ) -> tuple[str | None, dict]:
        """Collect stream into a complete response."""
        text_parts: list[str] = []
        usage: dict = {}

        for event in self.stream(messages, model, system_prompt=system_prompt):
            etype = event.get("type")

            if etype == "text_delta":
                text_parts.append(event.get("text", ""))
            elif etype == "result":
                usage = event.get("usage", {})
            elif etype == "error":
                raise RuntimeError(event.get("error", "Unknown CLI error"))

        text = "".join(text_parts) or None
        return text, usage

    def available_models(self) -> list[str]:
        return list(self.MODELS)


BACKENDS: dict[str, type[Backend]] = {
    "claude": ClaudeBackend,
}
