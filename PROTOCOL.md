# PROTOCOL: Opencode ↔ Clapi ↔ Claude Code CLI

## Architecture (Target: stream-json)

```
┌──────────┐     HTTP/SSE      ┌──────────┐  stdin/stdout NDJSON  ┌────────────────┐
│ Opencode │ ───────────────── │  Clapi   │ ────────────────────  │ Claude Code CLI │
│ (AI SDK) │  OpenAI-compat    │ (FastAPI)│  stream-json proto    │  (long-running) │
└──────────┘     :8080/v1      └──────────┘                       └────────────────┘
```

Key change: Claude Code CLI runs as a **long-lived subprocess** using `--input-format stream-json --output-format stream-json`, NOT one-shot `-p` mode. Tools execute natively inside Claude Code.

---

## 1. Claude CLI stream-json Protocol (the ground truth)

### Launch command
```bash
claude -p \
  --input-format stream-json \
  --output-format stream-json \
  --verbose \
  --model haiku
```

### Input (stdin → CLI), NDJSON — one JSON per line
```json
{"type":"user","message":{"role":"user","content":"read /etc/hostname"}}
```

### Output (CLI → stdout), NDJSON events in order:

#### A. Init event (first line, once per session)
```json
{
  "type": "system",
  "subtype": "init",
  "session_id": "uuid",
  "tools": ["Bash", "Read", "Write", "Edit", "Glob", "Grep", ...],
  "model": "claude-haiku-4-5-20251001",
  "permissionMode": "default"
}
```

#### B. Assistant message events (incremental, multiple per turn)
Each event is a snapshot of the message so far:
```json
{
  "type": "assistant",
  "message": {
    "role": "assistant",
    "content": [
      {"type": "thinking", "thinking": "I need to read the file..."},
      {"type": "tool_use", "id": "toolu_abc", "name": "Read", "input": {"file_path": "/etc/hostname"}},
      {"type": "text", "text": "The hostname is thor."}
    ],
    "usage": {"input_tokens": 10, "output_tokens": 65}
  },
  "session_id": "uuid"
}
```

Content block types:
- `thinking` — model's chain-of-thought (with `signature` for verification)
- `tool_use` — tool call (with `id`, `name`, `input`)
- `tool_result` — tool execution result (with `tool_use_id`, `content`)
- `text` — text output to user

#### C. Result event (final, once per turn)
```json
{
  "type": "result",
  "subtype": "success",
  "is_error": false,
  "num_turns": 2,
  "result": "The hostname is thor.",
  "duration_ms": 3500,
  "total_cost_usd": 0.035,
  "usage": {
    "input_tokens": 10,
    "output_tokens": 65,
    "cache_creation_input_tokens": 27891,
    "cache_read_input_tokens": 0
  }
}
```

---

## 2. Example: Full tool call flow (observed)

```
INPUT:  {"type":"user","message":{"role":"user","content":"read /etc/hostname"}}

OUTPUT (in order):
1. {"type":"system","subtype":"init", ...}                              ← session init
2. {"type":"assistant","message":{"content":[
     {"type":"thinking","thinking":"I need to read the file..."}
   ]}}                                                                   ← thinking
3. {"type":"assistant","message":{"content":[
     {"type":"thinking", ...},
     {"type":"tool_use","id":"toolu_abc","name":"Read","input":{"file_path":"/etc/hostname"}}
   ]}}                                                                   ← tool call
4. {"type":"assistant","message":{"content":[
     {"type":"thinking", ...},
     {"type":"tool_use", ...},
     {"type":"thinking","thinking":"The hostname is thor..."}
   ]}}                                                                   ← post-tool thinking
5. {"type":"assistant","message":{"content":[
     {"type":"thinking", ...},
     {"type":"tool_use", ...},
     {"type":"thinking", ...},
     {"type":"text","text":"The hostname is **thor**."}
   ]}}                                                                   ← final text
6. {"type":"result","num_turns":2,"result":"The hostname is **thor**."} ← done
```

Note: each `assistant` event is a SNAPSHOT (cumulative), not a delta. Clapi must diff consecutive snapshots to produce deltas.

---

## 3. Clapi Translation: stream-json → OpenAI SSE

### What Clapi must do:

1. **Maintain a long-running `claude` subprocess** per session (or pool)
2. **On request**: pipe `{"type":"user","message":{...}}` to stdin
3. **Read NDJSON** from stdout and translate to OpenAI SSE chunks:

| Claude CLI event | → | OpenAI SSE chunk |
|---|---|---|
| `thinking` block appears | → | (skip or map to reasoning_text delta) |
| `tool_use` block appears | → | `delta.tool_calls` with index, id, name, arguments |
| `text` block appears/grows | → | `delta.content` with new text |
| `result` event | → | `finish_reason: "stop"`, `usage`, `[DONE]` |

### Tool call mapping:

Claude CLI tool_use:
```json
{"type": "tool_use", "id": "toolu_abc", "name": "Read", "input": {"file_path": "/etc/hostname"}}
```

OpenAI SSE (what opencode expects):
```
data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"toolu_abc","type":"function","function":{"name":"Read","arguments":""}}]}}]}
data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"file_path\":\"/etc/hostname\"}"}}]}}]}
```

### Key difference from current approach:
- **Current**: Clapi fakes tool calls via `--json-schema`, model unreliable
- **Target**: Claude CLI executes tools natively, Clapi just exposes them as SSE events
- Tools execute INSIDE Claude Code (bash, read, write etc.) — opencode just sees the calls happen

---

## 4. What opencode needs (SSE format)

### Zod validation schema (from opencode source):
```typescript
{
  id: string | null,
  created: number | null,
  model: string | null,
  choices: [{
    delta: {
      role: "assistant" | null,
      content: string | null,
      tool_calls: [{
        index: number,           // REQUIRED
        id: string | null,       // REQUIRED on first per index
        function: {
          name: string | null,   // REQUIRED on first per index
          arguments: string | null
        }
      }] | null
    } | null,
    finish_reason: string | null
  }],
  usage: { prompt_tokens, completion_tokens, total_tokens } | null
}
```

### Thinking state machine:
- Enters "Thinking" when `delta.reasoning_text` is non-null
- Exits when `delta.content` or `delta.tool_calls` appears
- Also exits on stream flush (end of connection)
- **NEVER** send `content: ""` in initial role chunk — it triggers a premature text-delta

---

## 5. Remaining design decisions

### A. Tool calls: passthrough vs bridge?
- **Passthrough** (recommended): Claude Code runs tools, opencode shows activity
  - Pro: tools work 100%, native tool execution, no reliability issues
  - Con: opencode can't control/permission tool execution
- **Bridge**: intercept tool_use, forward to opencode, pipe result back
  - Pro: opencode controls tool execution
  - Con: requires `control_response` protocol support, complex

### B. Session lifecycle
- One `claude` subprocess per opencode session? Or shared pool?
- Session ID from init event maps to opencode session
- Need to handle subprocess crash/restart

### C. Multi-turn conversations
- Stream-json is inherently stateful — CLI maintains conversation history
- No need to flatten messages or replay history
- BUT: opencode sends full message history on each request (OpenAI convention)
- Clapi must decide: use CLI's state or replay history?

### D. Images
- Stream-json supports images natively (base64 in content array)
- Input format: `{"type":"user","message":{"role":"user","content":[{"type":"image","source":{"type":"base64","media_type":"image/png","data":"..."}}]}}`
- No more lossy conversion through `_build_prompt()`

### E. Thinking/reasoning
- `thinking` content blocks map directly to `reasoning_text` SSE field
- Signature field can be passed as `reasoning_opaque` for multi-turn
