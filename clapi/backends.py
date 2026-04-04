from __future__ import annotations

import json
import logging
import os
import re
import select
import subprocess
import tempfile
import threading
import uuid
from abc import ABC, abstractmethod
from html import escape as html_escape
from typing import Any, Generator

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT_FILE_THRESHOLD = 100_000  # bytes


class CLITimeoutError(RuntimeError):
    """Raised when the Claude CLI process exceeds the configured timeout."""


# ---------------------------------------------------------------------------
# Tool prompt injection & parsing
# ---------------------------------------------------------------------------


def _make_delimiter() -> str:
    """Generate a per-request UUID-based delimiter token to prevent spoofing."""
    return uuid.uuid4().hex[:12]


def format_tools_prompt(
    tools: list[dict],
    tool_choice: str | dict | None,
    delimiter: str,
) -> str:
    """Convert OpenAI tool definitions to an XML system prompt block.

    Uses a UUID-based delimiter in tag names so user content cannot
    accidentally or adversarially inject tool-call markers.
    """
    if not tools:
        return ""

    # Handle tool_choice="none" — don't include tools at all
    if tool_choice == "none":
        return ""

    open_tag = f"<tool_call_{delimiter}>"
    close_tag = f"</tool_call_{delimiter}>"

    lines = ["<available_tools>"]
    for t in tools:
        fn = t.get("function", {})
        name = fn.get("name", "")
        desc = fn.get("description", "")
        params = json.dumps(fn.get("parameters", {}))
        lines.append("<tool>")
        lines.append(f"<name>{html_escape(name)}</name>")
        if desc:
            lines.append(f"<description>{html_escape(desc)}</description>")
        lines.append(f"<parameters>{params}</parameters>")
        lines.append("</tool>")
    lines.append("</available_tools>")

    lines.append("")
    lines.append("When you want to call a tool, respond with this exact format:")
    lines.append(f"{open_tag}")
    lines.append("<name>TOOL_NAME</name>")
    lines.append('<arguments>{"param": "value"}</arguments>')
    lines.append(f"{close_tag}")
    lines.append("")
    lines.append("Rules:")
    lines.append("- The <arguments> content MUST be valid JSON matching the tool's parameters schema.")
    lines.append(f"- You may include multiple {open_tag}...{close_tag} blocks for multiple tool calls.")
    lines.append(f"- When using tool calls, output ONLY the {open_tag} blocks — no other text before, between, or after them. Do NOT predict, guess, or fabricate what the tool output might be.")
    lines.append("- If no tool is needed, respond with normal text without any tool call tags.")
    lines.append(f"- NEVER output <tool_result>, </tool_result>, or ANY XML tags containing '{delimiter}' in your text responses. Tool results are provided to you in the conversation history — do not echo or wrap them.")
    lines.append("- NEVER fabricate or hallucinate tool output. Wait for the actual result to be provided to you in a follow-up message.")

    # tool_choice-specific instructions
    if tool_choice == "required":
        lines.append("")
        lines.append("You MUST call at least one tool. Do not respond with plain text.")
    elif isinstance(tool_choice, dict):
        fn_obj = tool_choice.get("function", {})
        forced_name = fn_obj.get("name", "")
        if forced_name:
            lines.append("")
            lines.append(
                f'You MUST call the tool named "{forced_name}". '
                "Do not call any other tool and do not respond with plain text."
            )

    return "\n".join(lines)


def _sanitize_delimiter_xml(text: str, delimiter: str) -> str:
    """Strip any XML blocks containing the per-request delimiter from text.

    Claude sometimes invents tags like <tool_result_UUID>...</tool_result_UUID>
    that leak into visible output.  This removes entire blocks (including
    inner content) as well as orphaned open/close tags.
    """
    # First strip matched open/close blocks (e.g. <tool_result_UUID>..inner..</tool_result_UUID>)
    text = re.sub(
        rf"<([a-z_]+){re.escape(delimiter)}[^>]*>.*?</\1{re.escape(delimiter)}>",
        "",
        text,
        flags=re.DOTALL,
    )
    # Then strip any remaining orphaned tags with the delimiter
    text = re.sub(rf"</?[a-z_]+{re.escape(delimiter)}[^>]*>", "", text)
    return text


def parse_tool_calls(
    text: str, delimiter: str
) -> tuple[list[dict[str, Any]], str | None]:
    """Parse tool call blocks from Claude's text response.

    Uses string search (not pure regex on payload) for robustness.
    Returns (tool_calls, remaining_text).  remaining_text is None if
    the entire response was tool calls.
    """
    open_tag = f"<tool_call_{delimiter}>"
    close_tag = f"</tool_call_{delimiter}>"

    tool_calls: list[dict[str, Any]] = []
    remaining = text

    while True:
        start = remaining.find(open_tag)
        if start == -1:
            break
        end = remaining.find(close_tag, start + len(open_tag))
        if end == -1:
            # Unclosed tag — treat rest as text, don't execute partial call
            logger.warning("Unclosed tool_call tag, ignoring partial block")
            break

        block = remaining[start + len(open_tag) : end]
        remaining = remaining[:start] + remaining[end + len(close_tag) :]

        # Extract <name>...</name>
        name_match = re.search(r"<name>\s*(.*?)\s*</name>", block, re.DOTALL)
        if not name_match:
            logger.warning("Tool call block missing <name>, skipping")
            continue
        name = name_match.group(1).strip()

        # Extract <arguments>...</arguments>
        args_match = re.search(
            r"<arguments>\s*(.*?)\s*</arguments>", block, re.DOTALL
        )
        args_str = args_match.group(1).strip() if args_match else "{}"

        # Validate JSON
        try:
            parsed = json.loads(args_str)
            args_str = json.dumps(parsed)  # normalize
        except json.JSONDecodeError:
            # Light repair: strip trailing commas
            cleaned = re.sub(r",\s*([}\]])", r"\1", args_str)
            try:
                parsed = json.loads(cleaned)
                args_str = json.dumps(parsed)
            except json.JSONDecodeError:
                logger.warning(
                    "Tool call '%s' has invalid JSON arguments, passing raw", name
                )

        call_id = f"call_{uuid.uuid4().hex[:24]}"
        tool_calls.append(
            {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": args_str},
            }
        )

    remaining = _sanitize_delimiter_xml(remaining, delimiter).strip()
    return tool_calls, remaining if remaining else None


class ToolCallStreamBuffer:
    """Incremental state machine for detecting tool calls during streaming.

    Uses UUID-based delimiters to match tool call tags. Operates in three
    modes:
      - DETECTING: buffering initial text to determine if this is a tool
        call or plain text response
      - TEXT: passing through text deltas immediately
      - TOOL_CALL: buffering everything for batch parsing at stream end
    """

    def __init__(self, delimiter: str):
        self.delimiter = delimiter
        self.open_tag = f"<tool_call_{delimiter}>"
        self.buffer = ""
        self.mode = "detecting"  # "detecting" | "text" | "tool_call"

    def feed(self, text_delta: str) -> list[dict[str, Any]]:
        """Feed a text delta. Returns list of events to emit."""
        if self.mode == "text":
            cleaned = _sanitize_delimiter_xml(text_delta, self.delimiter)
            return [{"type": "text_delta", "text": cleaned}] if cleaned else []

        if self.mode == "tool_call":
            self.buffer += text_delta
            return []

        # detecting mode
        self.buffer += text_delta
        stripped = self.buffer.lstrip()

        if not stripped:
            return []  # only whitespace so far

        if stripped[0] != "<":
            # Starts with non-< character — it's text
            self.mode = "text"
            events = [{"type": "text_delta", "text": self.buffer}]
            self.buffer = ""
            return events

        # Starts with < — could be a tool call tag
        if stripped.startswith(self.open_tag):
            self.mode = "tool_call"
            return []

        if len(stripped) >= len(self.open_tag):
            # Starts with < but doesn't match our tag — it's text
            self.mode = "text"
            events = [{"type": "text_delta", "text": self.buffer}]
            self.buffer = ""
            return events

        # Still too short to decide (e.g. "<tool_ca" — keep detecting)
        return []

    def finish(self) -> list[dict[str, Any]]:
        """Called when stream ends. Returns final events."""
        if self.mode == "text":
            return []

        if self.mode == "detecting":
            # Never resolved — emit whatever we have as text
            if self.buffer:
                return [{"type": "text_delta", "text": self.buffer}]
            return []

        # tool_call mode — parse the buffered content
        tool_calls, remaining_text = parse_tool_calls(
            self.buffer, self.delimiter
        )
        if tool_calls:
            return [
                {
                    "type": "tool_calls",
                    "tool_calls": tool_calls,
                    "remaining_text": remaining_text,
                }
            ]

        # No valid tool calls found — emit buffer as text
        if self.buffer.strip():
            return [{"type": "text_delta", "text": self.buffer}]
        return []


# ---------------------------------------------------------------------------
# Backend ABC and Claude implementation
# ---------------------------------------------------------------------------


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
        tools: list[dict] | None = None,
        tool_choice: str | dict | None = None,
    ) -> tuple[str | None, dict, list[dict[str, Any]] | None]:
        """Run a completion and return (response_text, usage_dict, tool_calls)."""

    @abstractmethod
    def stream(
        self,
        messages: list[dict],
        model: str,
        *,
        system_prompt: str | None = None,
        tools: list[dict] | None = None,
        tool_choice: str | dict | None = None,
    ) -> Generator[dict[str, Any], None, None]:
        """Yield stream events (text/thinking deltas, tool_calls, result, error)."""

    @abstractmethod
    def available_models(self) -> list[str]:
        """Return list of model IDs this backend supports."""


class ClaudeBackend(Backend):
    """Claude backend using stream-json protocol with prompt-based tool support."""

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
            "--strict-mcp-config",
            "--permission-mode",
            "dontAsk",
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

        Multi-turn history is formatted as a structured transcript inside
        <conversation_history> tags.  The final user message is placed after
        the history block.  Images from all user turns are passed as Anthropic
        content blocks.
        """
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
        tools: list[dict] | None = None,
        tool_choice: str | dict | None = None,
    ) -> Generator[dict[str, Any], None, None]:
        """Stream events from claude CLI.

        The CLI executes tools natively (Bash, Read, Write, etc.).  Tool
        activity is surfaced as formatted text in the response so the
        client can see what Claude is doing.  Client-supplied tool
        definitions are ignored — the CLI has its own tools.
        """
        emitted_text_len = 0
        emitted_thinking_len = 0
        seen_tool_ids: set[str] = set()
        seen_result_ids: set[str] = set()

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
                tool_text_parts: list[str] = []

                for block in content:
                    btype = block.get("type")
                    if btype == "text":
                        full_text += block.get("text", "")
                    elif btype == "thinking":
                        full_thinking += block.get("thinking", "")
                    elif btype == "tool_use":
                        tid = block.get("id", "")
                        if tid and tid not in seen_tool_ids:
                            seen_tool_ids.add(tid)
                            name = block.get("name", "")
                            inp = block.get("input", {})
                            # Format tool call as visible text
                            # Format concisely per tool type
                            if name == "Bash" and isinstance(inp, dict):
                                cmd = inp.get("command", "")
                                tool_text_parts.append(f"\n> `$ {cmd}`\n")
                            elif name == "Read" and isinstance(inp, dict):
                                tool_text_parts.append(f"\n> Reading `{inp.get('file_path', '')}`\n")
                            elif name in ("Glob", "Grep") and isinstance(inp, dict):
                                pat = inp.get("pattern", "")
                                tool_text_parts.append(f"\n> {name}: `{pat}`\n")
                            elif name in ("Edit", "Write") and isinstance(inp, dict):
                                fp = inp.get("file_path", "")
                                tool_text_parts.append(f"\n> {name}: `{fp}`\n")
                            else:
                                inp_str = json.dumps(inp, indent=2) if inp else ""
                                tool_text_parts.append(f"\n> **{name}**: `{inp_str}`\n")
                    elif btype == "tool_result":
                        tid = block.get("tool_use_id", "")
                        if tid and tid not in seen_result_ids:
                            seen_result_ids.add(tid)
                            result_content = block.get("content", "")
                            if isinstance(result_content, list):
                                # Content blocks — extract text
                                texts = [
                                    p.get("text", "")
                                    for p in result_content
                                    if isinstance(p, dict) and p.get("type") == "text"
                                ]
                                result_content = "\n".join(texts)
                            if result_content:
                                # Keep results compact
                                lines = result_content.strip().split("\n")
                                if len(lines) <= 3:
                                    tool_text_parts.append(
                                        f"> {result_content.strip()}\n"
                                    )
                                else:
                                    tool_text_parts.append(
                                        f"\n```\n{result_content.strip()}\n```\n"
                                )

                # Yield thinking deltas
                if len(full_thinking) > emitted_thinking_len:
                    new_thinking = full_thinking[emitted_thinking_len:]
                    emitted_thinking_len = len(full_thinking)
                    yield {"type": "thinking_delta", "text": new_thinking}

                # Yield tool activity as text
                for part in tool_text_parts:
                    yield {"type": "text_delta", "text": part}

                # Yield text deltas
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
        tools: list[dict] | None = None,
        tool_choice: str | dict | None = None,
    ) -> tuple[str | None, dict, list[dict[str, Any]] | None]:
        """Collect stream into a complete response."""
        text_parts: list[str] = []
        usage: dict = {}

        for event in self.stream(
            messages,
            model,
            system_prompt=system_prompt,
            tools=tools,
            tool_choice=tool_choice,
        ):
            etype = event.get("type")

            if etype == "text_delta":
                text_parts.append(event.get("text", ""))
            elif etype == "result":
                usage = event.get("usage", {})
            elif etype == "error":
                raise RuntimeError(event.get("error", "Unknown CLI error"))

        text = "".join(text_parts) or None
        return text, usage, None

    def available_models(self) -> list[str]:
        return list(self.MODELS)


BACKENDS: dict[str, type[Backend]] = {
    "claude": ClaudeBackend,
}
