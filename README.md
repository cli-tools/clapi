# clapi

OpenAI-compatible API server that forwards requests to the Claude Code CLI. This lets tools like [opencode](https://opencode.ai), [OpenCommit](https://github.com/di-sukharev/opencommit), and other OpenAI-compatible clients use your existing Claude subscription instead of requiring a separate API key.

## Quick start

```bash
pip install .
clapi
```

Or run directly without installing:

```bash
python -m clapi.app
```

The server listens on `http://127.0.0.1:8080` by default.

## CLI options

| Option | Default | Description |
|---|---|---|
| `--host` | `127.0.0.1` | Bind address |
| `--port` | `8080` | Listen port |
| `--api-key` | *(none)* | Require this API key from clients |
| `--timeout` | `120` | CLI subprocess timeout (seconds) |
| `--log-level` | `info` | Logging level |

## API endpoints

- `POST /v1/chat/completions` — OpenAI-compatible chat completions (streaming and non-streaming)
- `GET /v1/models` — List available models (`opus`, `sonnet`, `haiku`)
- `GET /health` — Health check

## How it works

Each request spawns a `claude -p` subprocess using the stream-json protocol. The CLI executes tools natively (Bash, Read, Write, Edit, Glob, Grep) and clapi streams the response back as OpenAI-compatible SSE.

- **System prompts** are passed via `--system-prompt` CLI flag
- **Conversation history** is formatted as a structured transcript
- **Tool activity** (what Claude runs and the results) is surfaced as formatted markdown in the text response
- **Images** are passed through as Anthropic content blocks
- **Thinking/reasoning** is streamed via `reasoning_content` in delta chunks

Client-supplied `tools` and `tool_choice` fields are accepted but ignored — the CLI uses its own built-in tools. Tool calls and results are visible in the response text.

## Usage with opencode

Add to your opencode config (`~/.opencode/opencode.json`):

```json
{
  "provider": {
    "clapi": {
      "name": "CLAPI Local",
      "npm": "@ai-sdk/openai-compatible",
      "api": "http://localhost:8080/v1",
      "env": [],
      "models": {
        "sonnet": {
          "name": "Claude Sonnet CLAPI Local",
          "attachment": true,
          "reasoning": true,
          "tool_call": false,
          "temperature": false,
          "cost": { "input": 0, "output": 0 },
          "limit": { "context": 200000, "output": 16384 }
        }
      }
    }
  }
}
```

## Usage with OpenCommit

```bash
oco config set OCO_AI_PROVIDER=openai
oco config set OCO_API_URL=http://localhost:8080/v1
oco config set OCO_API_KEY=dummy
oco config set OCO_MODEL=haiku
```

## Example

```bash
# Non-streaming
curl -s http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"sonnet","messages":[{"role":"user","content":"What is the kernel version?"}]}'

# Streaming
curl -sN http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"sonnet","messages":[{"role":"user","content":"List files in /tmp"}],"stream":true}'
```

## Requirements

- [Claude Code CLI](https://docs.anthropic.com/en/docs/claude-code) installed and authenticated (subscription)
- Python 3.10+
- `fastapi`, `uvicorn`

## License

BSD Zero Clause License. See [LICENSE](LICENSE).
