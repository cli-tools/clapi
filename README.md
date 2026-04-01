# clapi

OpenAI-compatible API server that forwards requests to locally installed CLI tools (`claude`, `codex`). This lets tools like [OpenCommit](https://github.com/di-sukharev/opencommit) use your existing CLI subscription instead of requiring a separate API key.

## Quick start

```bash
pip install .

# Start with Claude backend
clapi --backend claude --model haiku

# Start with Codex backend
clapi --backend codex --model o3

# Start with Gemini backend
clapi --backend gemini --model gemini-2.5-flash
```

Or run directly without installing:

```bash
python -m clapi.app --backend claude --model haiku
```

The server listens on `http://127.0.0.1:8080` by default.

## Usage with OpenCommit

```bash
oco config set OCO_AI_PROVIDER=openai
oco config set OCO_API_URL=http://localhost:8080/v1
oco config set OCO_API_KEY=dummy
oco config set OCO_MODEL=haiku
```

Then run `oco` as usual in any git repo with staged changes.

## CLI options

| Option | Default | Description |
|---|---|---|
| `--backend` | `claude` | CLI backend: `claude`, `codex`, or `gemini` |
| `--model` | *(none)* | Default model passed to the CLI |
| `--host` | `127.0.0.1` | Bind address |
| `--port` | `8080` | Listen port |
| `--api-key` | *(none)* | Require this API key from clients |
| `--timeout` | `120` | CLI subprocess timeout (seconds) |
| `--log-level` | `info` | Logging level |

## API endpoints

- `POST /v1/chat/completions` — OpenAI-compatible chat completions (streaming and non-streaming)
- `GET /v1/models` — List available models
- `GET /health` — Health check

## Per-request backend override

Use `backend:model` syntax in the model field to override the backend for a single request:

```bash
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"codex:o3","messages":[{"role":"user","content":"Hello"}]}'
```

## Example

```bash
# Non-streaming
curl -s http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"haiku","messages":[{"role":"user","content":"Say hello in 3 words"}]}'

# Streaming
curl -sN http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"haiku","messages":[{"role":"user","content":"Say hello"}],"stream":true}'
```

## Supported backends

### Claude (`claude` CLI)

Requires [Claude Code](https://docs.anthropic.com/en/docs/claude-code) installed and authenticated. Models: `opus`, `sonnet`, `haiku` (or full names like `claude-sonnet-4-6`).

### Codex (`codex` CLI)

Requires [OpenAI Codex CLI](https://github.com/openai/codex) installed and authenticated. Models: `o3`, `o4-mini`, `codex-mini-latest`.

### Gemini (`gemini` CLI)

Requires [Gemini CLI](https://github.com/google-gemini/gemini-cli) installed and authenticated. Models: `gemini-2.5-pro`, `gemini-2.5-flash`, `gemini-3-flash-preview`.

## License

BSD Zero Clause License. See [LICENSE](LICENSE).
