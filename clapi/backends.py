from __future__ import annotations

import json
import logging
import subprocess
import sys
from abc import ABC, abstractmethod
from typing import Generator

logger = logging.getLogger(__name__)

# Maximum argument length before falling back to stdin piping.
# Linux default is 2MB; we use a conservative 128KB limit.
_MAX_ARG_LEN = 128 * 1024


def _build_prompt(messages: list[dict]) -> tuple[str | None, str]:
    """Extract system prompt and format remaining messages into a single prompt string.

    Returns (system_prompt_or_none, user_prompt).
    """
    system_parts: list[str] = []
    conversation: list[dict] = []

    for msg in messages:
        if msg["role"] == "system":
            system_parts.append(msg["content"])
        else:
            conversation.append(msg)

    system_prompt = "\n\n".join(system_parts) if system_parts else None

    # Single user message — pass directly
    if len(conversation) == 1 and conversation[0]["role"] == "user":
        return system_prompt, conversation[0]["content"]

    # Multi-turn — format with role prefixes
    parts: list[str] = []
    for msg in conversation:
        prefix = "User" if msg["role"] == "user" else "Assistant"
        parts.append(f"{prefix}: {msg['content']}")

    return system_prompt, "\n\n".join(parts)


class Backend(ABC):
    name: str

    def __init__(self, default_model: str | None = None, timeout: int = 120):
        self.default_model = default_model
        self.timeout = timeout

    def _resolve_model(self, requested: str | None) -> str | None:
        return requested or self.default_model

    @abstractmethod
    def complete(
        self, messages: list[dict], model: str | None = None, **kwargs
    ) -> tuple[str, dict]:
        """Run a completion and return (response_text, usage_dict)."""

    @abstractmethod
    def stream(
        self, messages: list[dict], model: str | None = None, **kwargs
    ) -> Generator[str, None, None]:
        """Yield response text chunks."""

    @abstractmethod
    def available_models(self) -> list[str]:
        """Return list of model IDs this backend supports."""


class ClaudeBackend(Backend):
    name = "claude"

    MODELS = [
        "claude-opus-4-6",
        "claude-sonnet-4-6",
        "claude-haiku-4-5-20251001",
        "opus",
        "sonnet",
        "haiku",
    ]

    def _build_cmd(
        self,
        prompt: str,
        system_prompt: str | None,
        model: str | None,
        output_format: str = "json",
        streaming: bool = False,
    ) -> tuple[list[str], str | None]:
        """Build the claude CLI command. Returns (cmd_args, stdin_data_or_none)."""
        cmd = ["claude", "-p", "--output-format", output_format]

        if streaming:
            cmd.extend(["--verbose", "--include-partial-messages"])

        if model:
            cmd.extend(["--model", model])

        if system_prompt:
            cmd.extend(["--system-prompt", system_prompt])

        # If prompt is too long for argv, pipe it via stdin instead
        stdin_data = None
        if len(prompt) > _MAX_ARG_LEN:
            stdin_data = prompt
        else:
            cmd.append(prompt)

        return cmd, stdin_data

    def complete(
        self, messages: list[dict], model: str | None = None, **kwargs
    ) -> tuple[str, dict]:
        model = self._resolve_model(model)
        system_prompt, prompt = _build_prompt(messages)
        cmd, stdin_data = self._build_cmd(prompt, system_prompt, model, output_format="json")

        logger.info("Running: %s", " ".join(cmd[:6]) + " ...")
        result = subprocess.run(
            cmd,
            input=stdin_data,
            capture_output=True,
            text=True,
            timeout=self.timeout,
        )

        if result.returncode != 0:
            raise RuntimeError(f"claude CLI failed (exit {result.returncode}): {result.stderr}")

        data = json.loads(result.stdout)

        if data.get("is_error"):
            raise RuntimeError(f"claude CLI error: {data.get('result', 'unknown error')}")

        text = data.get("result", "")
        usage_raw = data.get("usage", {})
        usage = {
            "prompt_tokens": usage_raw.get("input_tokens", 0)
            + usage_raw.get("cache_read_input_tokens", 0),
            "completion_tokens": usage_raw.get("output_tokens", 0),
            "total_tokens": (
                usage_raw.get("input_tokens", 0)
                + usage_raw.get("cache_read_input_tokens", 0)
                + usage_raw.get("output_tokens", 0)
            ),
        }
        return text, usage

    def stream(
        self, messages: list[dict], model: str | None = None, **kwargs
    ) -> Generator[str, None, None]:
        model = self._resolve_model(model)
        system_prompt, prompt = _build_prompt(messages)
        cmd, stdin_data = self._build_cmd(
            prompt, system_prompt, model, output_format="stream-json", streaming=True
        )

        logger.info("Streaming: %s", " ".join(cmd[:6]) + " ...")
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE if stdin_data else subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

        if stdin_data:
            proc.stdin.write(stdin_data)
            proc.stdin.close()

        try:
            for line in proc.stdout:
                line = line.strip()
                if not line:
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue

                # Look for text deltas in stream events
                if event.get("type") == "stream_event":
                    inner = event.get("event", {})
                    if inner.get("type") == "content_block_delta":
                        delta = inner.get("delta", {})
                        if delta.get("type") == "text_delta":
                            text = delta.get("text", "")
                            if text:
                                yield text
        finally:
            proc.wait()
            if proc.returncode and proc.returncode != 0:
                stderr = proc.stderr.read() if proc.stderr else ""
                logger.error("claude stream exited %d: %s", proc.returncode, stderr)

    def available_models(self) -> list[str]:
        return list(self.MODELS)


class CodexBackend(Backend):
    name = "codex"

    MODELS = [
        "o3",
        "o4-mini",
        "codex-mini-latest",
    ]

    def _build_cmd(
        self,
        prompt: str,
        system_prompt: str | None,
        model: str | None,
    ) -> tuple[list[str], str | None]:
        """Build the codex CLI command. Returns (cmd_args, stdin_data_or_none)."""
        cmd = ["codex", "exec", "--json", "-s", "read-only", "--skip-git-repo-check"]

        if model:
            cmd.extend(["-m", model])

        # Codex doesn't have a --system-prompt flag; prepend to the prompt
        full_prompt = prompt
        if system_prompt:
            full_prompt = f"[System Instructions]: {system_prompt}\n\n{prompt}"

        stdin_data = None
        if len(full_prompt) > _MAX_ARG_LEN:
            stdin_data = full_prompt
            cmd.append("-")  # read from stdin
        else:
            cmd.append(full_prompt)

        return cmd, stdin_data

    def complete(
        self, messages: list[dict], model: str | None = None, **kwargs
    ) -> tuple[str, dict]:
        model = self._resolve_model(model)
        system_prompt, prompt = _build_prompt(messages)
        cmd, stdin_data = self._build_cmd(prompt, system_prompt, model)

        logger.info("Running: %s", " ".join(cmd[:6]) + " ...")

        # codex reads from stdin if piped and no prompt arg, so we must handle carefully
        result = subprocess.run(
            cmd,
            input=stdin_data,
            capture_output=True,
            text=True,
            timeout=self.timeout,
        )

        if result.returncode != 0:
            raise RuntimeError(f"codex CLI failed (exit {result.returncode}): {result.stderr}")

        # Parse JSONL output for item.completed events
        text = ""
        usage = {}
        for line in result.stdout.strip().splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue

            if event.get("type") == "item.completed":
                item = event.get("item", {})
                text = item.get("text", text)

            if event.get("type") == "turn.completed":
                usage_raw = event.get("usage", {})
                usage = {
                    "prompt_tokens": usage_raw.get("input_tokens", 0)
                    + usage_raw.get("cached_input_tokens", 0),
                    "completion_tokens": usage_raw.get("output_tokens", 0),
                    "total_tokens": (
                        usage_raw.get("input_tokens", 0)
                        + usage_raw.get("cached_input_tokens", 0)
                        + usage_raw.get("output_tokens", 0)
                    ),
                }

        if not text:
            raise RuntimeError(f"codex returned no response. stderr: {result.stderr}")

        return text, usage

    def stream(
        self, messages: list[dict], model: str | None = None, **kwargs
    ) -> Generator[str, None, None]:
        # Codex doesn't support incremental streaming; collect and yield at once
        text, _ = self.complete(messages, model, **kwargs)
        yield text

    def available_models(self) -> list[str]:
        return list(self.MODELS)


class GeminiBackend(Backend):
    name = "gemini"

    MODELS = [
        "gemini-2.5-pro",
        "gemini-2.5-flash",
        "gemini-3-flash-preview",
    ]

    def _build_cmd(
        self,
        prompt: str,
        system_prompt: str | None,
        model: str | None,
        output_format: str = "json",
    ) -> tuple[list[str], str | None]:
        """Build the gemini CLI command. Returns (cmd_args, stdin_data_or_none)."""
        # Gemini CLI: -p requires the prompt as its value
        # For long prompts, pipe via stdin and use -p "" (stdin is appended to -p)
        full_prompt = prompt
        if system_prompt:
            full_prompt = f"[System Instructions]: {system_prompt}\n\n{prompt}"

        cmd = ["gemini", "-o", output_format]

        if model:
            cmd.extend(["-m", model])

        stdin_data = None
        if len(full_prompt) > _MAX_ARG_LEN:
            stdin_data = full_prompt
            cmd.extend(["-p", ""])
        else:
            cmd.extend(["-p", full_prompt])

        return cmd, stdin_data

    def complete(
        self, messages: list[dict], model: str | None = None, **kwargs
    ) -> tuple[str, dict]:
        model = self._resolve_model(model)
        system_prompt, prompt = _build_prompt(messages)
        cmd, stdin_data = self._build_cmd(prompt, system_prompt, model, output_format="json")

        logger.info("Running: %s", " ".join(cmd[:6]) + " ...")
        result = subprocess.run(
            cmd,
            input=stdin_data,
            capture_output=True,
            text=True,
            timeout=self.timeout,
        )

        if result.returncode != 0:
            raise RuntimeError(f"gemini CLI failed (exit {result.returncode}): {result.stderr}")

        data = json.loads(result.stdout)

        text = data.get("response", "")
        if not text:
            raise RuntimeError(f"gemini returned no response: {result.stdout[:200]}")

        # Extract token usage from stats
        stats = data.get("stats", {})
        models = stats.get("models", {})
        total_input = 0
        total_output = 0
        for model_stats in models.values():
            tokens = model_stats.get("tokens", {})
            total_input += tokens.get("input", 0)
            total_output += tokens.get("candidates", 0)

        usage = {
            "prompt_tokens": total_input,
            "completion_tokens": total_output,
            "total_tokens": total_input + total_output,
        }
        return text, usage

    def stream(
        self, messages: list[dict], model: str | None = None, **kwargs
    ) -> Generator[str, None, None]:
        model = self._resolve_model(model)
        system_prompt, prompt = _build_prompt(messages)
        cmd, stdin_data = self._build_cmd(
            prompt, system_prompt, model, output_format="stream-json"
        )

        logger.info("Streaming: %s", " ".join(cmd[:6]) + " ...")
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE if stdin_data else subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

        if stdin_data:
            proc.stdin.write(stdin_data)
            proc.stdin.close()

        try:
            for line in proc.stdout:
                line = line.strip()
                if not line:
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue

                # Gemini stream-json emits message events with role and content
                if event.get("type") == "message" and event.get("role") == "assistant":
                    text = event.get("content", "")
                    if text:
                        yield text
        finally:
            proc.wait()
            if proc.returncode and proc.returncode != 0:
                stderr = proc.stderr.read() if proc.stderr else ""
                logger.error("gemini stream exited %d: %s", proc.returncode, stderr)

    def available_models(self) -> list[str]:
        return list(self.MODELS)


BACKENDS: dict[str, type[Backend]] = {
    "claude": ClaudeBackend,
    "codex": CodexBackend,
    "gemini": GeminiBackend,
}
